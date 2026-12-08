// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::ffi::{self, SwaGroupDescFfi};
use crate::rope::{RopeConfig, HALF_ROPE_DIM};
use crate::{AttentionKernels, StepAttnMetadata};
use dsv4_core::{
    DevicePtr, EngineError, ModelConfig, Result, INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN,
    SWA_PAGE_TOKENS,
};
use dsv4_cuda::CudaStream;
use std::sync::Mutex;

pub const DEFAULT_MLA_DECODE_SPLITS: usize = 4;
pub const DEFAULT_MLA_SPLIT_MAX_TOKENS: usize = 32;
pub const DEFAULT_COMPRESSOR_RING_CAP: usize = 8;
/// DeepSeek V4 Flash verify block size (`draft_block_size = 5`) requires
/// non-causal SWA window width `window_size + 5 = 133` (`1` target + `5` draft tokens).
pub const DEFAULT_NUM_SPEC_TOKENS: usize = 5;
/// L2-resident prefill indexer sub-batch working-set target (`16 MiB` out of GB10's `24 MiB` L2,
/// leaving `8 MiB` for K-cache pages, `block_scores`, Q, and radix top-K).
pub const INDEXER_L2_SUBBATCH_BYTES: usize = 16 * 1024 * 1024;
/// Maximum FP32 dense logits elements (`16 MiB / 4 B`) per L2-tiled prefill sub-batch.
pub const INDEXER_L2_SUBBATCH_LOGITS_ELEMS: usize = INDEXER_L2_SUBBATCH_BYTES / 4;
/// Maximum candidate `(score, key_id)` pairs (`16 MiB / 8 B`) per L2-tiled prefill sub-batch.
pub const INDEXER_L2_SUBBATCH_CAND_ELEMS: usize = INDEXER_L2_SUBBATCH_BYTES / 8;
/// Upper bound on rows per prefill indexer sub-batch so short contexts stay L2-hot without bloat.
pub const INDEXER_L2_SUBBATCH_MAX_ROWS: usize = 256;
/// Minimum token count above which `sparse_indexer_topk_full` enables L2 sub-batching
/// (`<= 32` keeps decode/verify CUDA graphs 100% untouched).
pub const INDEXER_SUBBATCH_MIN_TOKENS: usize = 33;

/// Compute the L2-tiled prefill sub-batch row count `q_sub` (`1 <= q_sub <= num_tokens`) so each
/// sub-batch's `logits` or `(cand_scores, cand_ids)` working set fits inside `INDEXER_L2_SUBBATCH_BYTES`
/// (`16 MiB`).
///
/// - When `raw = INDEXER_L2_SUBBATCH_BYTES / bytes_per_token >= align`, rounds down to a multiple of
///   `align` (`64` for dense prefill `kIdxPrefillQChunk` full K-reuse tiles; `16` for candidate-masked).
/// - When `min_rows <= raw < align`, rounds down to a multiple of `min_rows` (`16` at 128K..262K).
/// - Never exceeds `max_rows.min(num_tokens)` and always returns at least `1` when `num_tokens > 0`.
pub fn indexer_prefill_subbatch_rows(
    num_tokens: usize,
    bytes_per_token: usize,
    align: usize,
    min_rows: usize,
    max_rows: usize,
) -> usize {
    if num_tokens == 0 {
        return 0;
    }
    let cap = max_rows.max(1).min(num_tokens);
    if bytes_per_token == 0 {
        return cap;
    }
    let raw = INDEXER_L2_SUBBATCH_BYTES / bytes_per_token;
    let align = align.max(1);
    let min_rows = min_rows.max(1);
    let aligned = if raw >= align {
        (raw / align) * align
    } else if raw >= min_rows {
        (raw / min_rows) * min_rows
    } else {
        raw.max(1)
    };
    aligned.min(cap).max(1)
}

/// Exact `(logits_elems, block_scores_elems, cand_elems)` capacities reserved by
/// [`CudaAttentionKernels::reserve_indexer_scratch_subbatched`] covering both decode/verify
/// (`<= max_decode_tokens` up to `max_seq_len`) and any L2-tiled prefill sub-batch (`<= 16 MiB`)
/// with zero late `cudaMalloc` up to `262,144` tokens.
pub fn indexer_subbatch_scratch_elems(
    max_decode_tokens: usize,
    max_seq_len: usize,
    min_compress_ratio: usize,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
) -> (usize, usize, usize) {
    let max_vis = max_seq_len / min_compress_ratio.max(1);
    let block_sz = candidate_block_size.max(1);
    let max_blocks = max_vis.div_ceil(block_sz);
    let decode_logits = max_decode_tokens.saturating_mul(max_vis);
    let decode_blocks = max_decode_tokens.saturating_mul(max_blocks);
    let decode_cands = max_decode_tokens
        .saturating_mul(candidate_topk_blocks)
        .saturating_mul(candidate_block_size);
    let logits_elems = decode_logits.max(INDEXER_L2_SUBBATCH_LOGITS_ELEMS);
    let min_subbatch_blocks =
        (INDEXER_L2_SUBBATCH_LOGITS_ELEMS / block_sz).saturating_add(INDEXER_L2_SUBBATCH_MAX_ROWS);
    let block_scores_elems = decode_blocks.max(min_subbatch_blocks);
    let cand_elems = if candidate_topk_blocks > 0 && candidate_block_size > 0 {
        decode_cands.max(INDEXER_L2_SUBBATCH_CAND_ELEMS)
    } else {
        0
    };
    (logits_elems, block_scores_elems, cand_elems)
}

/// Static device scratch & geometry configuration for `CudaAttentionKernels`.
#[derive(Debug, Clone)]
pub struct AttnWorkspaceConfig {
    pub head_dim: usize,
    pub local_heads: usize,
    pub window_size: usize,
    pub num_spec_tokens: usize,
    pub page_tokens: usize,
    pub kv_page_stride_bytes: usize,
    pub indexer_n_heads: usize,
    pub indexer_topk: usize,
    pub indexer_page_tokens: usize,
    pub indexer_page_stride_bytes: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub rms_norm_eps: f32,
    pub max_tokens: usize,
    pub max_reqs: usize,
    pub max_model_len: usize,
    pub block_table_stride: usize,
    pub compressor_ring_capacity: usize,
    pub mla_decode_splits: usize,
    pub rope: RopeConfig,
}

impl AttnWorkspaceConfig {
    pub fn from_model_config(
        cfg: &ModelConfig,
        tp_size: usize,
        max_tokens: usize,
        max_reqs: usize,
        max_model_len: usize,
    ) -> Result<Self> {
        let local_heads = cfg.local_attention_heads(tp_size)?;
        let page_tokens = SWA_PAGE_TOKENS;
        let block_table_stride = (max_model_len + page_tokens - 1) / page_tokens;
        Ok(Self {
            head_dim: cfg.head_dim,
            local_heads,
            window_size: cfg.sliding_window,
            num_spec_tokens: DEFAULT_NUM_SPEC_TOKENS.max(cfg.num_nextn_predict_layers),
            page_tokens,
            kv_page_stride_bytes: page_tokens * SWA_KV_BYTES_PER_TOKEN,
            indexer_n_heads: cfg.index_n_heads,
            indexer_topk: cfg.index_topk,
            indexer_page_tokens: page_tokens,
            indexer_page_stride_bytes: page_tokens * INDEXER_K_BYTES_PER_ROW,
            candidate_topk_blocks: cfg.candidate_topk_blocks,
            candidate_block_size: cfg.candidate_block_size,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            max_tokens,
            max_reqs,
            max_model_len,
            block_table_stride,
            compressor_ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
            mla_decode_splits: DEFAULT_MLA_DECODE_SPLITS,
            rope: RopeConfig::from_model_config(cfg),
        })
    }

    /// Override `num_spec_tokens` (e.g. from checkpoint `num_nextn_predict_layers`), setting
    /// non-causal SWA verify window width to `window_size + num_spec_tokens`.
    pub fn with_num_spec_tokens(mut self, num_spec_tokens: usize) -> Self {
        self.num_spec_tokens = num_spec_tokens;
        self
    }

    pub fn swa_width(&self) -> usize {
        self.window_size + self.num_spec_tokens
    }

    pub fn validate(&self) -> Result<()> {
        if self.head_dim != 512 {
            return Err(EngineError::Config {
                field: "head_dim".to_owned(),
                reason: format!("DeepSeek V4 SM121 attention requires head_dim=512, got {}", self.head_dim),
            });
        }
        if self.compressor_ring_capacity < 8 || !self.compressor_ring_capacity.is_power_of_two() {
            return Err(EngineError::Config {
                field: "compressor_ring_capacity".to_owned(),
                reason: "CircularBufferSpec requires power-of-two capacity >= 8".to_owned(),
            });
        }
        if self.page_tokens == 0 || self.indexer_page_tokens == 0 {
            return Err(EngineError::Config {
                field: "page_tokens".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if self.mla_decode_splits == 0 {
            return Err(EngineError::Config {
                field: "mla_decode_splits".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        if self.indexer_n_heads == 0 || self.indexer_n_heads > 64 {
            return Err(EngineError::Config {
                field: "indexer_n_heads".to_owned(),
                reason: format!("must be in 1..=64, got {}", self.indexer_n_heads),
            });
        }
        Ok(())
    }
}

/// One KV cache group entry for single-launch batched SWA metadata building.
#[derive(Debug, Clone, Copy)]
pub struct SwaGroupTarget {
    pub slot_mapping: DevicePtr,
    pub is_valid_token: DevicePtr,
    pub block_table: DevicePtr,
    pub block_table_stride: usize,
    pub swa_indices: DevicePtr,
    pub swa_indices_stride: usize,
    pub swa_lens: DevicePtr,
}

/// Explicit parameters for `compress_kv_step_v4` (supports V4 Flash C4 overlap `coff=2`,
/// `ape` positional bias, `head_dim=128` 132 B/row indexer compressor, and C128 `coff=1`).
#[derive(Debug, Clone, Copy)]
pub struct V4CompressorStepParams {
    pub kv_latent: DevicePtr,
    pub gate_logits: DevicePtr,
    pub ape: DevicePtr,
    pub positions: DevicePtr,
    pub token_to_req: DevicePtr,
    pub state_slot_mapping: DevicePtr,
    pub kv_slot_mapping: DevicePtr,
    pub state_ring: DevicePtr,
    pub rms_norm_weight: DevicePtr,
    pub out_pre_rope_latent: DevicePtr,
    pub compressed_kv_cache: DevicePtr,
    pub num_tokens: usize,
    pub compress_ratio: usize,
    pub head_dim: usize,
    pub coff: usize,
    pub ring_capacity: usize,
    pub input_is_bf16: bool,
    pub weight_is_bf16: bool,
    pub page_tokens: usize,
    pub page_stride_bytes: usize,
}

/// Explicit parameters for `sparse_indexer_topk_full`.
#[derive(Debug, Clone, Copy)]
pub struct IndexerStepParams {
    pub index_q_fp8: DevicePtr,
    pub index_weights: DevicePtr,
    pub index_k_cache: DevicePtr,
    pub out_topk_indices: DevicePtr,
    pub candidate_blocks: DevicePtr,
    pub cu_seqlens_q: DevicePtr,
    pub seq_lens: DevicePtr,
    pub block_tables: DevicePtr,
    pub slot_mapping: DevicePtr,
    pub num_tokens: usize,
    pub num_reqs: usize,
    pub is_causal: bool,
    pub compress_ratio: usize,
    pub max_seq_len: usize,
    pub is_candidate_source: bool,
    pub topk: usize,
    pub block_table_stride: usize,
    pub k_page_tokens: usize,
    pub k_page_stride_bytes: usize,
}

/// Explicit parameters for `sparse_mla_forward`.
#[derive(Debug, Clone, Copy)]
pub struct SparseMlaParams {
    pub q: DevicePtr,
    pub swa_kv_cache: DevicePtr,
    pub swa_indices: DevicePtr,
    pub swa_lens: DevicePtr,
    pub swa_stride: usize,
    pub swa_page_tokens: usize,
    pub swa_page_stride_bytes: usize,
    pub cmp_kv_cache: DevicePtr,
    pub cmp_indices: DevicePtr,
    pub cmp_block_table: DevicePtr,
    pub token_to_req: DevicePtr,
    pub cmp_stride: usize,
    pub cmp_bt_stride: usize,
    pub cmp_page_tokens: usize,
    pub cmp_page_stride_bytes: usize,
    pub cmp_indices_are_global: bool,
    pub attn_sink: DevicePtr,
    pub out_o: DevicePtr,
    pub num_tokens: usize,
    pub local_heads: usize,
    pub num_splits: usize,
    pub bmm1_scale: f32,
}

/// Per-layer compressed KV & indexer context bound ahead of `AttentionKernels` trait calls.
/// Keeps compressed KV/indexer slot mappings, block tables, and pre-RoPE latent output
/// strictly distinct from SWA `StepAttnMetadata` (mandatory for `compress_ratio > 1`
/// and `owns_k` layers).
#[derive(Debug, Clone, Copy, Default)]
pub struct CompressedStepContext {
    pub positions: DevicePtr,
    /// Compressed state slot mapping `[num_tokens] i64` (required when `compress_ratio > 1`).
    pub compressed_slot_mapping: DevicePtr,
    /// Compressed KV & indexer K-cache block table `[num_reqs, compressed_block_table_stride] i32`
    /// (distinct from SWA `meta.block_tables`; required when `compress_ratio > 1`).
    pub compressed_block_tables: DevicePtr,
    /// Stride of `compressed_block_tables` (`0` => `cfg.block_table_stride`).
    pub compressed_block_table_stride: usize,
    /// Optional pre-RoPE BF16 latent `[num_tokens, 512]` written by `compress_kv_step` for `owns_k` `wk(latent)`.
    pub out_pre_rope_latent: DevicePtr,
    /// Compressor `RMSNorm(512)` weight `[512]` (BF16 or F32).
    pub rms_norm_weight: DevicePtr,
    pub rms_norm_weight_is_bf16: bool,
    pub compressor_input_is_bf16: bool,
    /// Active layer's `compress_ratio` (`0` SWA-only base RoPE, `> 0` YaRN `compress_rope_theta`).
    pub layer_compress_ratio: usize,
    /// Current step max sequence length for indexer short-context bypass (`max_seq_len / cr <= topk`).
    pub indexer_max_seq_len: usize,
    /// Optional override for compressed KV stride (`0` => `indexer_topk` for sparse, `0` for dense).
    pub cmp_stride: usize,
    /// Optional override for compressed KV page tokens (`0` => `cfg.page_tokens`).
    pub cmp_page_tokens: usize,
    /// Optional override for compressed KV page stride bytes (`0` => `cmp_page_tokens * 528`).
    pub cmp_page_stride_bytes: usize,
    /// Optional per-token visible compressed lengths `[num_tokens] i32` for contiguous dense C128 MLA.
    pub cmp_dense_lens: DevicePtr,
}

struct DynamicState {
    ctx: CompressedStepContext,
    logits_cap_elems: usize,
    logits_dev: u64,
    cand_scores_cap: usize,
    cand_scores_dev: u64,
    cand_ids_dev: u64,
    cand_row_lens_dev: u64,
    block_scores_cap: usize,
    block_scores_dev: u64,
    num_blocks_dev: u64,
}

/// Native SM121 CUDA implementation of `AttentionKernels` for DeepSeek V4 Flash.
pub struct CudaAttentionKernels {
    cfg: AttnWorkspaceConfig,
    base_inv_freq: [f64; HALF_ROPE_DIM],
    compress_inv_freq: [f64; HALF_ROPE_DIM],
    // Preallocated device workspace buffers (zero dynamic allocation on decode/graph path).
    token_to_req_dev: u64,
    swa_indices_dev: u64,
    swa_lens_dev: u64,
    is_valid_dev: u64,
    vis_lens_dev: u64,
    compressor_ring_dev: u64,
    partial_m_dev: u64,
    partial_l_dev: u64,
    partial_o_dev: u64,
    partial_max_token_splits: usize,
    dyn_state: Mutex<DynamicState>,
}

unsafe impl Send for CudaAttentionKernels {}
unsafe impl Sync for CudaAttentionKernels {}

fn alloc_dev_zero(bytes: usize, label: &str) -> Result<u64> {
    let mut ptr = 0u64;
    ffi::cuda_check(
        unsafe { ffi::dsv4_attn_device_malloc_zero(bytes.max(16), &mut ptr) },
        label,
    )?;
    Ok(ptr)
}

fn stream_is_capturing(stream: CudaStream) -> Result<bool> {
    let mut capturing = 0i32;
    ffi::cuda_check(
        unsafe { ffi::dsv4_attn_stream_is_capturing(stream.0, &mut capturing) },
        "cudaStreamGetCaptureInfo",
    )?;
    Ok(capturing != 0)
}

fn check_not_capturing(stream: CudaStream, needed: usize, cap: usize, label: &str) -> Result<()> {
    if stream_is_capturing(stream)? {
        return Err(EngineError::Capacity(format!(
            "{label}: scratch capacity {cap} < needed {needed} during CUDA graph capture; call reserve_indexer_scratch() before capture"
        )));
    }
    Ok(())
}

/// Allocate-before-free device buffer growth so OOM never leaves a dangling freed pointer
/// (zero double-`cudaFree` risk) and CUDA graph capture fails loudly instead of calling `cudaMalloc`.
fn ensure_dev_buf(
    ptr: &mut u64,
    cap: &mut usize,
    needed: usize,
    elem_bytes: usize,
    stream: CudaStream,
    label: &str,
) -> Result<()> {
    if needed <= *cap && *ptr != 0 {
        return Ok(());
    }
    check_not_capturing(stream, needed, *cap, label)?;
    let new_ptr = alloc_dev_zero(needed * elem_bytes, label)?;
    let old = *ptr;
    *ptr = new_ptr;
    *cap = needed;
    if old != 0 {
        unsafe {
            let _ = ffi::dsv4_attn_device_free(old);
        }
    }
    Ok(())
}

/// Allocate-before-free growth for a paired buffer (`cand_scores_dev`, `cand_ids_dev`).
fn ensure_dev_buf_pair(
    ptr_a: &mut u64,
    ptr_b: &mut u64,
    cap: &mut usize,
    needed: usize,
    elem_bytes: usize,
    stream: CudaStream,
    label: &str,
) -> Result<()> {
    if needed <= *cap && *ptr_a != 0 && *ptr_b != 0 {
        return Ok(());
    }
    check_not_capturing(stream, needed, *cap, label)?;
    let new_a = alloc_dev_zero(needed * elem_bytes, label)?;
    let new_b = match alloc_dev_zero(needed * elem_bytes, label) {
        Ok(p) => p,
        Err(e) => {
            unsafe {
                let _ = ffi::dsv4_attn_device_free(new_a);
            }
            return Err(e);
        }
    };
    let old_a = *ptr_a;
    let old_b = *ptr_b;
    *ptr_a = new_a;
    *ptr_b = new_b;
    *cap = needed;
    unsafe {
        if old_a != 0 {
            let _ = ffi::dsv4_attn_device_free(old_a);
        }
        if old_b != 0 {
            let _ = ffi::dsv4_attn_device_free(old_b);
        }
    }
    Ok(())
}

/// Pure SM121 split-K selector for sparse MLA given `(num_tokens, local_heads, max_local_heads, has_cmp)`
/// bounded by `partial_max_token_splits`.
///
/// - `32h, TILE_K=32` multi-split (`local_heads > 16 && num_tokens >= 6`): targets `<= 48` CTAs
///   (`1` full wave across GB10's 48 SMs via `48 / (num_tokens * head_blocks)`), giving
///   `r=6 -> 8`, `r=8 -> 6`, `r=12 -> 4` (exact 1 SWA + 4 CMP tiles/CTA), `r=16 -> 3`,
///   `r=24 -> 2` (halving `partial_o` traffic `478 -> 239 MiB/38L`), and `r >= 25 -> 1`
///   (direct BF16 output with fused `inv_rope`, zero `partial_o` / merge launch).
/// - `16h, TILE_K=16` (`num_tokens < 6` or `local_heads <= 16`): keeps `40` CTAs at `r=1` and
///   `96` CTAs for `r=2..5`.
pub fn recommend_mla_splits_for(
    num_tokens: usize,
    local_heads: usize,
    max_local_heads: usize,
    has_cmp: bool,
    partial_max_token_splits: usize,
) -> usize {
    if num_tokens == 0 || local_heads == 0 || local_heads > max_local_heads {
        return 1;
    }
    let max_by_buf = partial_max_token_splits / num_tokens;
    if max_by_buf <= 1 {
        return 1;
    }
    let use_32h = local_heads > 16 && num_tokens >= 6;
    let head_blocks = if use_32h {
        (local_heads + 31) / 32
    } else {
        (local_heads + 15) / 16
    };
    let target_splits = if !has_cmp {
        // SWA-only (~4-9 tiles): minimize merge overhead once CTAs >= 16.
        match num_tokens {
            1 => 8,
            2..=4 => 4,
            5..=8 => 2,
            _ => 1,
        }
    } else if use_32h {
        // 32h TILE_K=32 with overlapped cp.async + L1 KV prefetch (decode T <= 32): 1 full wave
        // (<= 48 CTAs) across GB10's 48 SMs halves partial_o traffic (478 -> 239 MiB/38L at r=16..24).
        (48 / (num_tokens * head_blocks)).clamp(1, 20)
    } else {
        // 16h TILE_K=16 (r < 6 or local_heads <= 16): target 40 CTAs at r=1, 96 CTAs at r=2..5.
        let target_ctas = if num_tokens == 1 { 40 } else { 96 };
        let want = (target_ctas + num_tokens * head_blocks - 1) / (num_tokens * head_blocks);
        want.clamp(1, 20)
    };
    target_splits.min(max_by_buf).max(1)
}

impl CudaAttentionKernels {
    pub fn new(cfg: AttnWorkspaceConfig) -> Result<Self> {
        cfg.validate()?;
        ffi::cuda_check(unsafe { ffi::dsv4_attn_init_kernels() }, "dsv4_attn_init_kernels")?;
        let base_inv_freq = cfg.rope.base_inv_freqs();
        let compress_inv_freq = cfg.rope.compress_inv_freqs();

        // RAII guard frees every prior allocation if any subsequent malloc fails.
        struct DevInitGuard(Vec<u64>);
        impl DevInitGuard {
            fn alloc(&mut self, bytes: usize, label: &str) -> Result<u64> {
                let p = alloc_dev_zero(bytes, label)?;
                self.0.push(p);
                Ok(p)
            }
        }
        impl Drop for DevInitGuard {
            fn drop(&mut self) {
                for p in self.0.drain(..) {
                    if p != 0 {
                        unsafe {
                            let _ = ffi::dsv4_attn_device_free(p);
                        }
                    }
                }
            }
        }

        let mut g = DevInitGuard(Vec::with_capacity(12));
        let swa_width = cfg.swa_width();
        let token_to_req_dev = g.alloc(cfg.max_tokens * 4, "malloc(token_to_req)")?;
        let swa_indices_dev = g.alloc(cfg.max_tokens * swa_width * 4, "malloc(swa_indices)")?;
        let swa_lens_dev = g.alloc(cfg.max_tokens * 4, "malloc(swa_lens)")?;
        let is_valid_dev = g.alloc(cfg.max_tokens, "malloc(is_valid)")?;
        let vis_lens_dev = g.alloc(cfg.max_tokens * 4, "malloc(vis_lens)")?;
        let compressor_ring_dev = g.alloc(
            cfg.max_reqs * cfg.compressor_ring_capacity * (2 * cfg.head_dim) * 4,
            "malloc(compressor_ring)",
        )?;

        let partial_max_tokens = cfg.max_tokens.min(DEFAULT_MLA_SPLIT_MAX_TOKENS).max(1);
        let partial_max_token_splits = (partial_max_tokens * cfg.mla_decode_splits).max(24);
        let partial_slots = partial_max_token_splits * cfg.local_heads;
        let partial_m_dev = g.alloc(partial_slots * 4, "malloc(partial_m)")?;
        let partial_l_dev = g.alloc(partial_slots * 4, "malloc(partial_l)")?;
        let partial_o_dev = g.alloc(partial_slots * cfg.head_dim * 4, "malloc(partial_o)")?;

        let num_blocks_dev = g.alloc(cfg.max_tokens * 4, "malloc(num_blocks)")?;
        let cand_row_lens_dev = g.alloc(cfg.max_tokens * 4, "malloc(cand_row_lens)")?;

        // Preallocate candidate-masked indexer scratch for decode batches (L > 20).
        let cand_elems = partial_max_tokens * cfg.candidate_topk_blocks * cfg.candidate_block_size;
        let cand_scores_dev = g.alloc(cand_elems * 4, "malloc(cand_scores)")?;
        let cand_ids_dev = g.alloc(cand_elems * 4, "malloc(cand_ids)")?;

        // Disarm RAII guard now that ownership moves into `CudaAttentionKernels`.
        g.0.clear();

        Ok(Self {
            cfg,
            base_inv_freq,
            compress_inv_freq,
            token_to_req_dev,
            swa_indices_dev,
            swa_lens_dev,
            is_valid_dev,
            vis_lens_dev,
            compressor_ring_dev,
            partial_m_dev,
            partial_l_dev,
            partial_o_dev,
            partial_max_token_splits,
            dyn_state: Mutex::new(DynamicState {
                ctx: CompressedStepContext {
                    rms_norm_weight_is_bf16: true,
                    ..CompressedStepContext::default()
                },
                logits_cap_elems: 0,
                logits_dev: 0,
                cand_scores_cap: cand_elems,
                cand_scores_dev,
                cand_ids_dev,
                cand_row_lens_dev,
                block_scores_cap: 0,
                block_scores_dev: 0,
                num_blocks_dev,
            }),
        })
    }

    pub fn config(&self) -> &AttnWorkspaceConfig {
        &self.cfg
    }

    pub fn base_inv_freq(&self) -> &[f64; HALF_ROPE_DIM] {
        &self.base_inv_freq
    }

    pub fn compress_inv_freq(&self) -> &[f64; HALF_ROPE_DIM] {
        &self.compress_inv_freq
    }

    /// Select the exact DeepSeek V4 Flash rotary frequency schedule for a layer:
    /// - `compress_ratio == 0` (SWA-only + MTP drafter): `rope_theta` (`10000`).
    /// - `compress_ratio > 0` (`cr == 4` and `cr == 128`):
    ///   YaRN `compress_rope_theta` (`160000`, `factor = 16`, `orig = 65536`, `mscale = 0`).
    pub fn inv_freq_for(&self, compress_ratio: usize) -> &[f64; HALF_ROPE_DIM] {
        if compress_ratio > 0 {
            &self.compress_inv_freq
        } else {
            &self.base_inv_freq
        }
    }

    pub fn token_to_req_ptr(&self) -> DevicePtr {
        DevicePtr(self.token_to_req_dev)
    }

    pub fn swa_indices_ptr(&self) -> DevicePtr {
        DevicePtr(self.swa_indices_dev)
    }

    pub fn swa_lens_ptr(&self) -> DevicePtr {
        DevicePtr(self.swa_lens_dev)
    }

    pub fn is_valid_ptr(&self) -> DevicePtr {
        DevicePtr(self.is_valid_dev)
    }

    pub fn compressor_ring_ptr(&self) -> DevicePtr {
        DevicePtr(self.compressor_ring_dev)
    }

    /// Bind full compressed KV/indexer context for subsequent `AttentionKernels` trait calls.
    pub fn bind_compressed_context(&self, ctx: CompressedStepContext) -> Result<()> {
        let mut st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
            op: "bind_compressed_context".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })?;
        st.ctx = ctx;
        Ok(())
    }

    /// Legacy convenience wrapper around `bind_compressed_context` preserving existing callers.
    pub fn bind_step_context(
        &self,
        positions: DevicePtr,
        rms_norm_weight: DevicePtr,
        rms_norm_weight_is_bf16: bool,
        compressor_input_is_bf16: bool,
        indexer_compress_ratio: usize,
        indexer_max_seq_len: usize,
    ) -> Result<()> {
        let mut st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
            op: "bind_step_context".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })?;
        st.ctx.positions = positions;
        st.ctx.rms_norm_weight = rms_norm_weight;
        st.ctx.rms_norm_weight_is_bf16 = rms_norm_weight_is_bf16;
        st.ctx.compressor_input_is_bf16 = compressor_input_is_bf16;
        st.ctx.layer_compress_ratio = indexer_compress_ratio;
        st.ctx.indexer_max_seq_len = indexer_max_seq_len;
        Ok(())
    }

    /// Single-launch batched SWA metadata builder across multiple KV cache groups.
    pub fn build_batched_swa_metadata_groups(
        &self,
        stream: CudaStream,
        groups: &[SwaGroupTarget],
        cu_seqlens_q: DevicePtr,
        seq_lens: DevicePtr,
        replay_start: DevicePtr,
        num_tokens: usize,
        num_reqs: usize,
        num_lens: usize,
        window_size: usize,
        swa_width: usize,
        block_size: usize,
        is_causal: bool,
    ) -> Result<()> {
        if groups.is_empty() || num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > self.cfg.max_tokens {
            return Err(EngineError::Capacity(format!(
                "num_tokens {num_tokens} > max_tokens {}",
                self.cfg.max_tokens
            )));
        }

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_build_token_to_req(
                    cu_seqlens_q.0,
                    num_reqs as i32,
                    num_tokens as i32,
                    self.token_to_req_dev,
                    stream.0,
                )
            },
            "dsv4_attn_build_token_to_req",
        )?;

        let descs: Vec<SwaGroupDescFfi> = groups
            .iter()
            .map(|g| SwaGroupDescFfi {
                slot_mapping: g.slot_mapping.0,
                is_valid_tok: g.is_valid_token.0,
                block_table: g.block_table.0,
                block_table_stride: g.block_table_stride as i32,
                _pad0: 0,
                swa_indices: g.swa_indices.0,
                swa_indices_stride: g.swa_indices_stride as i32,
                _pad1: 0,
                swa_lens: g.swa_lens.0,
            })
            .collect();

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_build_batched_swa_metadata(
                    descs.as_ptr(),
                    descs.len() as i32,
                    cu_seqlens_q.0,
                    seq_lens.0,
                    self.token_to_req_dev,
                    replay_start.0,
                    num_tokens as i32,
                    num_lens as i32,
                    window_size as i32,
                    swa_width as i32,
                    block_size as i32,
                    if is_causal { 1 } else { 0 },
                    stream.0,
                )
            },
            "dsv4_attn_build_batched_swa_metadata",
        )
    }

    /// Preallocate dense, L20 candidate-block, and L>20 candidate-masked indexer scratch buffers
    /// ahead of CUDA graph capture so no `cudaMalloc`/`cudaFree` occurs while capturing.
    pub fn reserve_indexer_scratch(
        &self,
        max_tokens: usize,
        max_seq_len: usize,
        min_compress_ratio: usize,
    ) -> Result<()> {
        let max_vis = max_seq_len / min_compress_ratio.max(1);
        if max_tokens == 0 || max_vis == 0 {
            return Ok(());
        }
        let mut st_guard = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
            op: "reserve_indexer_scratch".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })?;
        let st = &mut *st_guard;
        let no_stream = CudaStream(0);
        let needed_logits = max_tokens * max_vis;
        ensure_dev_buf(
            &mut st.logits_dev,
            &mut st.logits_cap_elems,
            needed_logits,
            4,
            no_stream,
            "reserve(indexer_logits)",
        )?;
        let max_blocks =
            (max_vis + self.cfg.candidate_block_size - 1) / self.cfg.candidate_block_size;
        let needed_blocks = max_tokens * max_blocks;
        ensure_dev_buf(
            &mut st.block_scores_dev,
            &mut st.block_scores_cap,
            needed_blocks,
            4,
            no_stream,
            "reserve(block_scores)",
        )?;
        let needed_cands = max_tokens * self.cfg.candidate_topk_blocks * self.cfg.candidate_block_size;
        if needed_cands > 0 {
            ensure_dev_buf_pair(
                &mut st.cand_scores_dev,
                &mut st.cand_ids_dev,
                &mut st.cand_scores_cap,
                needed_cands,
                4,
                no_stream,
                "reserve(cand_scores)",
            )?;
        }
        Ok(())
    }

    /// Preallocate indexer scratch sized for BOTH decode/verify CUDA graphs (`max_decode_tokens`
    /// up to `max_seq_len`) AND L2-tiled prefill sub-batches (`<= 16 MiB` FP32 `logits_dev`,
    /// `<= 2 MiB` `block_scores_dev`, `<= 16 MiB` `cand_scores/ids_dev`).
    ///
    /// For `24 x 262,144`, reserves `43 MiB/rank` total (vs `580 MiB` monolithic `2048 x 36K`),
    /// freeing `~537 MiB/rank` (`1.07 GiB` across TP=2) for KV cache with zero late `cudaMalloc`
    /// across all prefill lengths up to `262,144` tokens.
    pub fn reserve_indexer_scratch_subbatched(
        &self,
        max_decode_tokens: usize,
        max_seq_len: usize,
        min_compress_ratio: usize,
    ) -> Result<()> {
        let max_vis = max_seq_len / min_compress_ratio.max(1);
        if max_vis == 0 {
            return Ok(());
        }
        let (needed_logits, needed_blocks, needed_cands) = indexer_subbatch_scratch_elems(
            max_decode_tokens,
            max_seq_len,
            min_compress_ratio,
            self.cfg.candidate_topk_blocks,
            self.cfg.candidate_block_size,
        );
        let mut st_guard = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
            op: "reserve_indexer_scratch_subbatched".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })?;
        let st = &mut *st_guard;
        let no_stream = CudaStream(0);
        ensure_dev_buf(
            &mut st.logits_dev,
            &mut st.logits_cap_elems,
            needed_logits,
            4,
            no_stream,
            "reserve_subbatch(indexer_logits)",
        )?;
        ensure_dev_buf(
            &mut st.block_scores_dev,
            &mut st.block_scores_cap,
            needed_blocks,
            4,
            no_stream,
            "reserve_subbatch(block_scores)",
        )?;
        if needed_cands > 0 {
            ensure_dev_buf_pair(
                &mut st.cand_scores_dev,
                &mut st.cand_ids_dev,
                &mut st.cand_scores_cap,
                needed_cands,
                4,
                no_stream,
                "reserve_subbatch(cand_scores)",
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn indexer_scratch_caps_for_test(&self) -> (usize, usize, usize) {
        let st = self.dyn_state.lock().expect("dyn_state mutex");
        (st.logits_cap_elems, st.block_scores_cap, st.cand_scores_cap)
    }

    /// V4 Flash (`0731`) KV / indexer compressor supporting C4 overlap (`coff=2`), `ape`,
    /// `head_dim` in `{512, 128}` (`528 B/row` or `132 B/row`), and C128 (`coff=1`).
    pub fn compress_kv_step_v4(
        &self,
        stream: CudaStream,
        p: &V4CompressorStepParams,
    ) -> Result<()> {
        self.compress_kv_step_v4_strided(stream, p, p.coff * p.head_dim, p.coff * p.head_dim)
    }

    /// Strided V4 Flash (`0731`) KV / indexer compressor.
    pub fn compress_kv_step_v4_strided(
        &self,
        stream: CudaStream,
        p: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        if p.compress_ratio == 0 {
            return Err(EngineError::Config {
                field: "compress_ratio".to_owned(),
                reason: "compress_kv_step_v4 requires compress_ratio >= 1".to_owned(),
            });
        }
        if p.head_dim != 512 && p.head_dim != 128 {
            return Err(EngineError::Config {
                field: "head_dim".to_owned(),
                reason: format!("compress_kv_step_v4 requires head_dim in {{128, 512}}, got {}", p.head_dim),
            });
        }
        if p.coff != 1 && p.coff != 2 {
            return Err(EngineError::Config {
                field: "coff".to_owned(),
                reason: format!("compress_kv_step_v4 requires coff in {{1, 2}}, got {}", p.coff),
            });
        }
        let kv_cols = p.coff * p.head_dim;
        if kv_row_stride < kv_cols {
            return Err(EngineError::Config {
                field: "kv_row_stride".to_owned(),
                reason: format!(
                    "kv_row_stride ({kv_row_stride}) must be >= coff * head_dim ({kv_cols})"
                ),
            });
        }
        let gate_cols = p.coff * p.head_dim;
        if p.compress_ratio > 1 && gate_row_stride < gate_cols {
            return Err(EngineError::Config {
                field: "gate_row_stride".to_owned(),
                reason: format!(
                    "gate_row_stride ({gate_row_stride}) must be >= coff * head_dim ({gate_cols})"
                ),
            });
        }
        let elem_b = if p.input_is_bf16 { 2 } else { 4 };
        let overlap = if p.compress_ratio > 1 {
            p.compress_ratio * p.coff
        } else {
            0
        };
        let max_sub = if p.compress_ratio > 1 {
            let min_cap = overlap.max(8);
            if p.ring_capacity < min_cap || !p.ring_capacity.is_power_of_two() {
                return Err(EngineError::Config {
                    field: "ring_capacity".to_owned(),
                    reason: format!(
                        "requires power-of-two ring_capacity >= {min_cap}, got {}",
                        p.ring_capacity
                    ),
                });
            }
            if p.ring_capacity > overlap {
                p.ring_capacity - overlap
            } else {
                p.ring_capacity
            }
        } else {
            p.num_tokens
        };

        let freqs = self.inv_freq_for(p.compress_ratio);
        let mut tok_off = 0usize;
        while tok_off < p.num_tokens {
            let sub = (p.num_tokens - tok_off).min(max_sub);
            let kv_ptr = p.kv_latent.offset_bytes(tok_off * kv_row_stride * elem_b);
            let gate_ptr = if p.gate_logits.is_null() {
                DevicePtr::NULL
            } else {
                p.gate_logits.offset_bytes(tok_off * gate_row_stride * elem_b)
            };
            let pos_ptr = p.positions.offset_bytes(tok_off * 8);
            let t2r_ptr = p.token_to_req.offset_bytes(tok_off * 4);
            let state_sm_ptr = if p.state_slot_mapping.is_null() {
                DevicePtr::NULL
            } else {
                p.state_slot_mapping.offset_bytes(tok_off * 8)
            };
            let kv_sm_ptr = p.kv_slot_mapping.offset_bytes(tok_off * 8);
            let out_pre_ptr = if p.out_pre_rope_latent.is_null() {
                DevicePtr::NULL
            } else {
                p.out_pre_rope_latent.offset_bytes(tok_off * p.head_dim * 2)
            };

            if p.compress_ratio > 1 {
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_save_compressor_state_v4(
                            kv_ptr.0,
                            gate_ptr.0,
                            p.ape.0,
                            pos_ptr.0,
                            t2r_ptr.0,
                            state_sm_ptr.0,
                            p.state_ring.0,
                            sub as i32,
                            p.compress_ratio as i32,
                            p.head_dim as i32,
                            p.coff as i32,
                            p.ring_capacity as i32,
                            if p.input_is_bf16 { 1 } else { 0 },
                            kv_row_stride as i32,
                            gate_row_stride as i32,
                            stream.0,
                        )
                    },
                    "dsv4_attn_save_compressor_state_v4",
                )?;
            }

            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_compress_norm_rope_quant_v4(
                        kv_ptr.0,
                        p.state_ring.0,
                        pos_ptr.0,
                        t2r_ptr.0,
                        kv_sm_ptr.0,
                        p.rms_norm_weight.0,
                        out_pre_ptr.0,
                        p.compressed_kv_cache.0,
                        sub as i32,
                        p.compress_ratio as i32,
                        p.head_dim as i32,
                        p.coff as i32,
                        p.ring_capacity as i32,
                        if p.input_is_bf16 { 1 } else { 0 },
                        if p.weight_is_bf16 { 1 } else { 0 },
                        self.cfg.rms_norm_eps,
                        p.page_tokens as i32,
                        p.page_stride_bytes as i64,
                        kv_row_stride as i32,
                        freqs.as_ptr(),
                        stream.0,
                    )
                },
                "dsv4_attn_compress_norm_rope_quant_v4",
            )?;

            tok_off += sub;
        }
        Ok(())
    }

    pub fn compress_kv_idx_cr128_fused(
        &self,
        stream: CudaStream,
        kv: &V4CompressorStepParams,
        idx: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        if kv.num_tokens == 0 {
            return Ok(());
        }
        let max_sub = kv
            .ring_capacity
            .saturating_sub(128)
            .min(idx.ring_capacity.saturating_sub(128))
            .max(1);
        let elem_b = if kv.input_is_bf16 { 2 } else { 4 };
        let freqs = self.inv_freq_for(128);
        let mut tok_off = 0usize;
        while tok_off < kv.num_tokens {
            let sub = (kv.num_tokens - tok_off).min(max_sub);
            let kv_ptr = kv.kv_latent.offset_bytes(tok_off * kv_row_stride * elem_b);
            let kv_gate_ptr = if kv.gate_logits.is_null() {
                DevicePtr::NULL
            } else {
                kv.gate_logits.offset_bytes(tok_off * gate_row_stride * elem_b)
            };
            let idx_ptr = idx.kv_latent.offset_bytes(tok_off * kv_row_stride * elem_b);
            let idx_gate_ptr = if idx.gate_logits.is_null() {
                DevicePtr::NULL
            } else {
                idx.gate_logits.offset_bytes(tok_off * gate_row_stride * elem_b)
            };
            let pos_ptr = kv.positions.offset_bytes(tok_off * 8);
            let t2r_ptr = kv.token_to_req.offset_bytes(tok_off * 4);
            let state_sm_ptr = if kv.state_slot_mapping.is_null() {
                DevicePtr::NULL
            } else {
                kv.state_slot_mapping.offset_bytes(tok_off * 8)
            };
            let kv_sm_ptr = kv.kv_slot_mapping.offset_bytes(tok_off * 8);
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_compress_kv_idx_cr128_fused(
                        kv_ptr.0,
                        kv_gate_ptr.0,
                        kv.ape.0,
                        kv.state_ring.0,
                        kv.rms_norm_weight.0,
                        kv.compressed_kv_cache.0,
                        kv.ring_capacity as i32,
                        kv.page_stride_bytes as i64,
                        idx_ptr.0,
                        idx_gate_ptr.0,
                        idx.ape.0,
                        idx.state_ring.0,
                        idx.rms_norm_weight.0,
                        idx.compressed_kv_cache.0,
                        idx.ring_capacity as i32,
                        idx.page_stride_bytes as i64,
                        pos_ptr.0,
                        t2r_ptr.0,
                        state_sm_ptr.0,
                        kv_sm_ptr.0,
                        sub as i32,
                        if kv.input_is_bf16 { 1 } else { 0 },
                        if kv.weight_is_bf16 { 1 } else { 0 },
                        self.cfg.rms_norm_eps,
                        kv.page_tokens as i32,
                        kv_row_stride as i32,
                        gate_row_stride as i32,
                        freqs.as_ptr(),
                        stream.0,
                    )
                },
                "dsv4_attn_compress_kv_idx_cr128_fused",
            )?;
            tok_off += sub;
        }
        Ok(())
    }

    /// `owns_k` FP8 indexer K-cache store (`132 B/row` = 128 FP8 E4M3 + 4 FP32 scale).
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_k_norm_rope_store(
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
        if num_tokens == 0 {
            return Ok(());
        }
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_indexer_k_norm_rope_store(
                    k_pre.0,
                    k_norm_weight.0,
                    positions.0,
                    k_slot_mapping.0,
                    index_k_cache.0,
                    num_tokens as i32,
                    compress_ratio.max(1) as i32,
                    if input_is_bf16 { 1 } else { 0 },
                    if weight_is_bf16 { 1 } else { 0 },
                    self.cfg.rms_norm_eps,
                    page_tokens as i32,
                    page_stride_bytes as i64,
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_indexer_k_norm_rope_store",
        )
    }

    /// Fused indexer Q RoPE (last 64 dims) + FP8 E4M3 quant + weight-fold:
    /// `out_weights = weights_in * q_scale * 128^-0.5 * n_heads^-0.5`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_q_rope_quant(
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
        if num_tokens == 0 {
            return Ok(());
        }
        let n_heads = self.cfg.indexer_n_heads;
        let softmax_head_scale = (128.0f32).powf(-0.5) * (n_heads as f32).powf(-0.5);
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_indexer_q_rope_quant(
                    q_raw.0,
                    weights_in.0,
                    positions.0,
                    out_q_fp8.0,
                    out_weights.0,
                    num_tokens as i32,
                    n_heads as i32,
                    if weights_is_bf16 { 1 } else { 0 },
                    softmax_head_scale,
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_indexer_q_rope_quant",
        )
    }

    /// Strided / ColumnParallel indexer Q RoPE + FP8 E4M3 quant + weight-fold.
    ///
    /// - `local_heads`: heads owned by this rank (`16` for TP=2 ColumnParallel `indexer.wq_b`).
    /// - `global_n_heads`: total indexer heads (`32`); ALWAYS used for `softmax_head_scale`
    ///   (`128^-0.5 * global_n_heads^-0.5`) to preserve exact numerical parity across TP sizes.
    /// - `weights_row_stride` / `weights_col_offset`: read `weights_in[t * stride + col_offset + h]`
    ///   directly from either contiguous `[T, global_n_heads]` or fused compressor `[T, 1056|544]`.
    /// - `weights_round_bf16`: when `weights_is_bf16 == false`, rounds each loaded FP32 weight
    ///   through BF16 (`__float2bfloat16`) for bit-exact parity with standalone BF16 `weights_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_q_rope_quant_strided(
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
        if num_tokens == 0 {
            return Ok(());
        }
        if local_heads == 0 || global_n_heads == 0 || local_heads > global_n_heads {
            return Err(EngineError::Config {
                field: "local_heads".to_owned(),
                reason: format!(
                    "expected 1 <= local_heads ({local_heads}) <= global_n_heads ({global_n_heads})"
                ),
            });
        }
        if weights_col_offset + local_heads > weights_row_stride {
            return Err(EngineError::Config {
                field: "weights_row_stride".to_owned(),
                reason: format!(
                    "weights_col_offset ({weights_col_offset}) + local_heads ({local_heads}) > weights_row_stride ({weights_row_stride})"
                ),
            });
        }
        let softmax_head_scale = (128.0f32).powf(-0.5) * (global_n_heads as f32).powf(-0.5);
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_indexer_q_rope_quant_strided(
                    q_raw.0,
                    weights_in.0,
                    positions.0,
                    out_q_fp8.0,
                    out_weights.0,
                    num_tokens as i32,
                    local_heads as i32,
                    if weights_is_bf16 { 1 } else { 0 },
                    weights_row_stride as i32,
                    weights_col_offset as i32,
                    if weights_round_bf16 { 1 } else { 0 },
                    softmax_head_scale,
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_indexer_q_rope_quant_strided",
        )
    }

    /// Unpack all-gathered per-rank `[q_fp8(T * local_heads * 128) | w_f32(T * local_heads * 4)]`
    /// shards (`[tp_size, shard_stride_bytes]`) into contiguous `out_q_fp8 [T, total_heads, 128]`
    /// and `out_weights [T, total_heads]`.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_unpack_gathered_q_weights(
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
        if num_tokens == 0 {
            return Ok(());
        }
        if tp_size == 0 || local_heads == 0 {
            return Err(EngineError::Config {
                field: "tp_size".to_owned(),
                reason: format!("expected tp_size ({tp_size}) > 0 and local_heads ({local_heads}) > 0"),
            });
        }
        let min_shard_bytes = num_tokens * local_heads * 132;
        if shard_stride_bytes < min_shard_bytes || (shard_stride_bytes & 15) != 0 {
            return Err(EngineError::Config {
                field: "shard_stride_bytes".to_owned(),
                reason: format!(
                    "shard_stride_bytes ({shard_stride_bytes}) must be 16B-aligned and >= {min_shard_bytes}"
                ),
            });
        }
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_indexer_unpack_gathered_q_weights(
                    gathered.0,
                    out_q_fp8.0,
                    out_weights.0,
                    num_tokens as i32,
                    tp_size as i32,
                    local_heads as i32,
                    shard_stride_bytes as i64,
                    stream.0,
                )
            },
            "dsv4_attn_indexer_unpack_gathered_q_weights",
        )
    }

    /// Full FP8 sparse indexer (`132 B/row` K-cache):
    /// - Short-context bypass when `max_seq_len / cr <= topk`;
    /// - Dense paged FP8 MQA ReLU logits + L20 top-2048 candidate block write (`is_candidate_source`);
    /// - Candidate-pruned paged FP8 MQA ReLU logits for `L > 20` (`!is_candidate_source && !candidate_blocks.is_null()`);
    /// - Deterministic radix top-K (`topk = 512`).
    ///
    /// For prefill batches (`p.num_tokens >= INDEXER_SUBBATCH_MIN_TOKENS`, i.e., `> 32`), tiles
    /// query tokens into L2-resident sub-batches (`<= 16 MiB` logits or `cand_scores + cand_ids`)
    /// so `radix_topk` consumes scores hot out of L2 instead of spilling hundreds of MiB to DRAM.
    /// Decode/verify batches (`<= 32`, incl. CUDA graphs) take the monolithic path unchanged.
    pub fn sparse_indexer_topk_full(
        &self,
        stream: CudaStream,
        p: &IndexerStepParams,
    ) -> Result<()> {
        self.sparse_indexer_topk_full_inner(stream, p, false)
    }

    #[cfg(test)]
    pub(crate) fn sparse_indexer_topk_full_monolithic_for_test(
        &self,
        stream: CudaStream,
        p: &IndexerStepParams,
    ) -> Result<()> {
        self.sparse_indexer_topk_full_inner(stream, p, true)
    }

    fn sparse_indexer_topk_full_inner(
        &self,
        stream: CudaStream,
        p: &IndexerStepParams,
        force_monolithic: bool,
    ) -> Result<()> {
        if p.num_tokens == 0 {
            return Ok(());
        }
        let cr = p.compress_ratio.max(1);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_build_token_to_req(
                    p.cu_seqlens_q.0,
                    p.num_reqs as i32,
                    p.num_tokens as i32,
                    self.token_to_req_dev,
                    stream.0,
                )
            },
            "dsv4_attn_build_token_to_req(indexer)",
        )?;
        let mut st_guard = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
            op: "sparse_indexer_topk_full".to_owned(),
            code: -1,
            message: "mutex poisoned".to_owned(),
        })?;
        let st = &mut *st_guard;

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_indexer_compute_vis_lens(
                    p.cu_seqlens_q.0,
                    p.seq_lens.0,
                    self.token_to_req_dev,
                    p.slot_mapping.0,
                    p.num_tokens as i32,
                    p.num_reqs as i32,
                    cr as i32,
                    if p.is_causal { 1 } else { 0 },
                    self.cfg.candidate_block_size as i32,
                    self.vis_lens_dev,
                    st.num_blocks_dev,
                    stream.0,
                )
            },
            "dsv4_attn_indexer_compute_vis_lens",
        )?;

        let max_vis_keys = p.max_seq_len / cr;
        // Direct all-candidates bypass when `max_seq_len // cr <= topk`.
        if max_vis_keys <= p.topk {
            return ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_indexer_short_context_bypass(
                        self.vis_lens_dev,
                        p.out_topk_indices.0,
                        p.candidate_blocks.0,
                        p.num_tokens as i32,
                        p.topk as i32,
                        if p.is_candidate_source { 1 } else { 0 },
                        self.cfg.candidate_topk_blocks as i32,
                        self.cfg.candidate_block_size as i32,
                        stream.0,
                    )
                },
                "dsv4_attn_indexer_short_context_bypass",
            );
        }

        let use_candidate_mask = !p.is_candidate_source && !p.candidate_blocks.is_null();
        if use_candidate_mask {
            let cand_row_stride = self.cfg.candidate_topk_blocks;
            let cand_active_cap = ((max_vis_keys + self.cfg.candidate_block_size - 1)
                / self.cfg.candidate_block_size)
                .min(cand_row_stride)
                .max(1);
            let cand_stride = cand_active_cap * self.cfg.candidate_block_size;
            let cand_subbatch = if force_monolithic {
                false
            } else if p.num_tokens >= INDEXER_SUBBATCH_MIN_TOKENS {
                true
            } else if st.cand_scores_cap >= INDEXER_L2_SUBBATCH_CAND_ELEMS
                && p.num_tokens.saturating_mul(cand_stride) > st.cand_scores_cap
            {
                !stream_is_capturing(stream)?
            } else {
                false
            };
            let q_sub = if cand_subbatch {
                indexer_prefill_subbatch_rows(
                    p.num_tokens,
                    cand_stride.saturating_mul(8),
                    16,
                    16,
                    INDEXER_L2_SUBBATCH_MAX_ROWS,
                )
            } else {
                p.num_tokens
            };
            let needed = q_sub * cand_stride;
            ensure_dev_buf_pair(
                &mut st.cand_scores_dev,
                &mut st.cand_ids_dev,
                &mut st.cand_scores_cap,
                needed,
                4,
                stream,
                "realloc(cand_scores)",
            )?;
            let mut t0 = 0usize;
            while t0 < p.num_tokens {
                let sub_n = (p.num_tokens - t0).min(q_sub);
                let q_ptr = p.index_q_fp8.0 + (t0 * self.cfg.indexer_n_heads * 128) as u64;
                let w_ptr = p.index_weights.0 + (t0 * self.cfg.indexer_n_heads * 4) as u64;
                let t2r_ptr = self.token_to_req_dev + (t0 * 4) as u64;
                let vis_ptr = self.vis_lens_dev + (t0 * 4) as u64;
                let cand_blk_ptr = p.candidate_blocks.0 + (t0 * cand_row_stride * 4) as u64;
                let out_topk_ptr = p.out_topk_indices.0 + (t0 * p.topk * 4) as u64;
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_indexer_paged_mqa_logits_candidates(
                            q_ptr,
                            w_ptr,
                            p.index_k_cache.0,
                            p.block_tables.0,
                            t2r_ptr,
                            vis_ptr,
                            cand_blk_ptr,
                            st.cand_scores_dev,
                            st.cand_ids_dev,
                            st.cand_row_lens_dev,
                            sub_n as i32,
                            self.cfg.indexer_n_heads as i32,
                            p.block_table_stride as i32,
                            p.k_page_tokens as i32,
                            p.k_page_stride_bytes as i64,
                            cand_row_stride as i32,
                            cand_active_cap as i32,
                            self.cfg.candidate_block_size as i32,
                            stream.0,
                        )
                    },
                    "dsv4_attn_indexer_paged_mqa_logits_candidates",
                )?;

                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_indexer_radix_topk(
                            st.cand_scores_dev,
                            st.cand_ids_dev,
                            st.cand_row_lens_dev,
                            out_topk_ptr,
                            sub_n as i32,
                            cand_stride as i32,
                            p.topk as i32,
                            stream.0,
                        )
                    },
                    "dsv4_attn_indexer_radix_topk(candidates)",
                )?;
                t0 += sub_n;
            }
            return Ok(());
        }

        // Dense paged FP8 Tensor Core MQA ReLU logits path (L2, L8, L14, L20).
        // When L20 candidate source has standard block size 8, fuse block-max reduction
        // directly inside the Tensor Core kernel (saves 1 launch + DRAM re-read).
        //
        // Also enable sub-batching for eager multi-turn prefill slices (`25..=32` tokens at
        // 244K..262K) whenever monolithic `num_tokens * max_vis_keys` (or `block_scores`) would
        // exceed already-reserved sub-batch scratch — preventing `ensure_dev_buf` from calling
        // `cudaFree` on pointers baked into captured decode CUDA graphs while still failing loudly
        // via `check_not_capturing` if an unreserved shape is captured.
        let want_cand_blocks = p.is_candidate_source && !p.candidate_blocks.is_null();
        let max_blocks = if want_cand_blocks {
            (max_vis_keys + self.cfg.candidate_block_size - 1) / self.cfg.candidate_block_size
        } else {
            0
        };
        let dense_overflows_reserved = st.logits_cap_elems >= INDEXER_L2_SUBBATCH_LOGITS_ELEMS
            && (p.num_tokens.saturating_mul(max_vis_keys) > st.logits_cap_elems
                || (want_cand_blocks
                    && p.num_tokens.saturating_mul(max_blocks) > st.block_scores_cap));
        let dense_subbatch = if force_monolithic {
            false
        } else if p.num_tokens >= INDEXER_SUBBATCH_MIN_TOKENS {
            true
        } else if dense_overflows_reserved {
            !stream_is_capturing(stream)?
        } else {
            false
        };
        let q_sub = if dense_subbatch {
            indexer_prefill_subbatch_rows(
                p.num_tokens,
                max_vis_keys.saturating_mul(4),
                64,
                16,
                INDEXER_L2_SUBBATCH_MAX_ROWS,
            )
        } else {
            p.num_tokens
        };
        let needed_logits = q_sub * max_vis_keys;
        ensure_dev_buf(
            &mut st.logits_dev,
            &mut st.logits_cap_elems,
            needed_logits,
            4,
            stream,
            "realloc(indexer_logits)",
        )?;

        if want_cand_blocks {
            let needed_blocks = q_sub * max_blocks;
            ensure_dev_buf(
                &mut st.block_scores_dev,
                &mut st.block_scores_cap,
                needed_blocks,
                4,
                stream,
                "realloc(block_scores)",
            )?;
        }
        let fuse_block_reduce = want_cand_blocks && self.cfg.candidate_block_size == 8;

        if !dense_subbatch {
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_indexer_paged_mqa_logits_dense(
                        p.index_q_fp8.0,
                        p.index_weights.0,
                        p.index_k_cache.0,
                        p.block_tables.0,
                        p.cu_seqlens_q.0,
                        self.vis_lens_dev,
                        st.logits_dev,
                        if fuse_block_reduce { st.block_scores_dev } else { 0 },
                        if fuse_block_reduce { st.num_blocks_dev } else { 0 },
                        p.num_tokens as i32,
                        p.num_reqs as i32,
                        self.cfg.indexer_n_heads as i32,
                        p.block_table_stride as i32,
                        p.k_page_tokens as i32,
                        p.k_page_stride_bytes as i64,
                        max_vis_keys as i32,
                        max_blocks as i32,
                        stream.0,
                    )
                },
                "dsv4_attn_indexer_paged_mqa_logits_dense",
            )?;

            // L20 candidate source: write top-2048 candidate blocks (fused when block_size == 8).
            if want_cand_blocks {
                if !fuse_block_reduce {
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_attn_indexer_reduce_candidate_blocks(
                                st.logits_dev,
                                self.vis_lens_dev,
                                st.block_scores_dev,
                                st.num_blocks_dev,
                                p.num_tokens as i32,
                                max_vis_keys as i32,
                                self.cfg.candidate_block_size as i32,
                                max_blocks as i32,
                                stream.0,
                            )
                        },
                        "dsv4_attn_indexer_reduce_candidate_blocks",
                    )?;
                }
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_indexer_radix_topk(
                            st.block_scores_dev,
                            0,
                            st.num_blocks_dev,
                            p.candidate_blocks.0,
                            p.num_tokens as i32,
                            max_blocks as i32,
                            self.cfg.candidate_topk_blocks as i32,
                            stream.0,
                        )
                    },
                    "dsv4_attn_indexer_radix_topk(candidate_blocks)",
                )?;
            }

            // Select top-K (512) compressed keys per query token.
            return ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_indexer_radix_topk(
                        st.logits_dev,
                        0,
                        self.vis_lens_dev,
                        p.out_topk_indices.0,
                        p.num_tokens as i32,
                        max_vis_keys as i32,
                        p.topk as i32,
                        stream.0,
                    )
                },
                "dsv4_attn_indexer_radix_topk(dense)",
            );
        }

        // L2-tiled prefill dense path (`p.num_tokens > 32`): compute logits + immediate radix_topk
        // per `q_sub` slice (`<= 16 MiB`) while `logits_dev` & `block_scores_dev` remain hot in L2.
        let mut t0 = 0usize;
        while t0 < p.num_tokens {
            let sub_n = (p.num_tokens - t0).min(q_sub);
            let t1 = t0 + sub_n;
            let vis_ptr = self.vis_lens_dev + (t0 * 4) as u64;
            let out_topk_ptr = p.out_topk_indices.0 + (t0 * p.topk * 4) as u64;

            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_indexer_paged_mqa_logits_dense_range(
                        p.index_q_fp8.0,
                        p.index_weights.0,
                        p.index_k_cache.0,
                        p.block_tables.0,
                        p.cu_seqlens_q.0,
                        self.vis_lens_dev,
                        st.logits_dev,
                        if fuse_block_reduce { st.block_scores_dev } else { 0 },
                        t0 as i32,
                        t1 as i32,
                        p.num_reqs as i32,
                        self.cfg.indexer_n_heads as i32,
                        p.block_table_stride as i32,
                        p.k_page_tokens as i32,
                        p.k_page_stride_bytes as i64,
                        max_vis_keys as i32,
                        max_blocks as i32,
                        stream.0,
                    )
                },
                "dsv4_attn_indexer_paged_mqa_logits_dense_range",
            )?;

            if want_cand_blocks {
                let num_blk_ptr = st.num_blocks_dev + (t0 * 4) as u64;
                let cand_out_ptr =
                    p.candidate_blocks.0 + (t0 * self.cfg.candidate_topk_blocks * 4) as u64;
                if !fuse_block_reduce {
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_attn_indexer_reduce_candidate_blocks(
                                st.logits_dev,
                                vis_ptr,
                                st.block_scores_dev,
                                num_blk_ptr,
                                sub_n as i32,
                                max_vis_keys as i32,
                                self.cfg.candidate_block_size as i32,
                                max_blocks as i32,
                                stream.0,
                            )
                        },
                        "dsv4_attn_indexer_reduce_candidate_blocks(subbatch)",
                    )?;
                }
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_attn_indexer_radix_topk(
                            st.block_scores_dev,
                            0,
                            num_blk_ptr,
                            cand_out_ptr,
                            sub_n as i32,
                            max_blocks as i32,
                            self.cfg.candidate_topk_blocks as i32,
                            stream.0,
                        )
                    },
                    "dsv4_attn_indexer_radix_topk(candidate_blocks,subbatch)",
                )?;
            }

            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_attn_indexer_radix_topk(
                        st.logits_dev,
                        0,
                        vis_ptr,
                        out_topk_ptr,
                        sub_n as i32,
                        max_vis_keys as i32,
                        p.topk as i32,
                        stream.0,
                    )
                },
                "dsv4_attn_indexer_radix_topk(dense,subbatch)",
            )?;

            t0 = t1;
        }
        Ok(())
    }

    /// Choose SM121-optimal split-K factor for sparse MLA given `(num_tokens, local_heads, has_cmp)`
    /// while staying within the preallocated `partial_max_token_splits` workspace.
    pub fn recommend_mla_splits(&self, num_tokens: usize, local_heads: usize, has_cmp: bool) -> usize {
        recommend_mla_splits_for(
            num_tokens,
            local_heads,
            self.cfg.local_heads,
            has_cmp,
            self.partial_max_token_splits,
        )
    }

    /// Contiguous dense C128 MLA forward (`cmp_indices == NULL`, iterating `0..cmp_dense_lens[t]`).
    pub fn sparse_mla_forward_dense_cmp(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        cmp_dense_lens: DevicePtr,
    ) -> Result<()> {
        if p.num_tokens == 0 || p.local_heads == 0 {
            return Ok(());
        }
        let has_cmp = !p.cmp_kv_cache.is_null() && !cmp_dense_lens.is_null();
        let req_splits = if p.num_splits == 0 {
            self.recommend_mla_splits(p.num_tokens, p.local_heads, has_cmp)
        } else {
            p.num_splits
        };
        let use_splits = if req_splits > 1
            && p.local_heads <= self.cfg.local_heads
            && p.num_tokens.saturating_mul(req_splits) <= self.partial_max_token_splits
        {
            req_splits
        } else {
            1
        };

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_sparse_mla_forward_dense_cmp(
                    p.q.0,
                    p.swa_kv_cache.0,
                    p.swa_indices.0,
                    p.swa_lens.0,
                    p.cmp_kv_cache.0,
                    cmp_dense_lens.0,
                    p.cmp_block_table.0,
                    p.token_to_req.0,
                    p.attn_sink.0,
                    self.partial_m_dev,
                    self.partial_l_dev,
                    self.partial_o_dev,
                    p.out_o.0,
                    p.num_tokens as i32,
                    p.local_heads as i32,
                    use_splits as i32,
                    p.swa_stride as i32,
                    p.swa_page_tokens as i32,
                    p.swa_page_stride_bytes as i64,
                    p.cmp_stride as i32,
                    p.cmp_bt_stride as i32,
                    p.cmp_page_tokens as i32,
                    p.cmp_page_stride_bytes as i64,
                    if p.cmp_indices_are_global { 1 } else { 0 },
                    p.bmm1_scale,
                    stream.0,
                )
            },
            "dsv4_attn_sparse_mla_forward_dense_cmp",
        )
    }

    /// Contiguous dense C128 MLA forward with fused inverse GPT-J/YaRN RoPE epilogue.
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_forward_dense_cmp_with_inv_rope(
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
        if p.num_tokens == 0 || p.local_heads == 0 {
            return Ok(());
        }
        if group_major && (heads_per_group == 0 || local_groups * heads_per_group != p.local_heads) {
            return Err(EngineError::TensorMismatch {
                tensor: "sparse_mla_forward_dense_cmp_with_inv_rope".to_owned(),
                reason: format!(
                    "expected local_groups * heads_per_group == local_heads ({}), got {local_groups} * {heads_per_group}",
                    p.local_heads
                ),
            });
        }
        let has_cmp = !p.cmp_kv_cache.is_null() && !cmp_dense_lens.is_null();
        let req_splits = if p.num_splits == 0 {
            self.recommend_mla_splits(p.num_tokens, p.local_heads, has_cmp)
        } else {
            p.num_splits
        };
        let use_splits = if req_splits > 1
            && p.local_heads <= self.cfg.local_heads
            && p.num_tokens.saturating_mul(req_splits) <= self.partial_max_token_splits
        {
            req_splits
        } else {
            1
        };
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_sparse_mla_forward_dense_cmp_with_inv_rope(
                    p.q.0,
                    p.swa_kv_cache.0,
                    p.swa_indices.0,
                    p.swa_lens.0,
                    p.cmp_kv_cache.0,
                    cmp_dense_lens.0,
                    p.cmp_block_table.0,
                    p.token_to_req.0,
                    p.attn_sink.0,
                    self.partial_m_dev,
                    self.partial_l_dev,
                    self.partial_o_dev,
                    out_o_rot.0,
                    positions.0,
                    p.num_tokens as i32,
                    p.local_heads as i32,
                    heads_per_group as i32,
                    if group_major { 1 } else { 0 },
                    use_splits as i32,
                    p.swa_stride as i32,
                    p.swa_page_tokens as i32,
                    p.swa_page_stride_bytes as i64,
                    p.cmp_stride as i32,
                    p.cmp_bt_stride as i32,
                    p.cmp_page_tokens as i32,
                    p.cmp_page_stride_bytes as i64,
                    if p.cmp_indices_are_global { 1 } else { 0 },
                    p.bmm1_scale,
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_sparse_mla_forward_dense_cmp_with_inv_rope",
        )
    }

    /// Multi-split Sparse MLA decode/verify (`num_splits == 0` => auto-tuned for SM121)
    /// and 1-split prefill (`num_splits == 1`).
    pub fn sparse_mla_forward(&self, stream: CudaStream, p: &SparseMlaParams) -> Result<()> {
        if p.num_tokens == 0 || p.local_heads == 0 {
            return Ok(());
        }
        let has_cmp = !p.cmp_kv_cache.is_null() && !p.cmp_indices.is_null() && p.cmp_stride > 0;
        let req_splits = if p.num_splits == 0 {
            self.recommend_mla_splits(p.num_tokens, p.local_heads, has_cmp)
        } else {
            p.num_splits
        };
        let use_splits = if req_splits > 1
            && p.local_heads <= self.cfg.local_heads
            && p.num_tokens.saturating_mul(req_splits) <= self.partial_max_token_splits
        {
            req_splits
        } else {
            1
        };

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_sparse_mla_forward(
                    p.q.0,
                    p.swa_kv_cache.0,
                    p.swa_indices.0,
                    p.swa_lens.0,
                    p.cmp_kv_cache.0,
                    p.cmp_indices.0,
                    p.cmp_block_table.0,
                    p.token_to_req.0,
                    p.attn_sink.0,
                    self.partial_m_dev,
                    self.partial_l_dev,
                    self.partial_o_dev,
                    p.out_o.0,
                    p.num_tokens as i32,
                    p.local_heads as i32,
                    use_splits as i32,
                    p.swa_stride as i32,
                    p.swa_page_tokens as i32,
                    p.swa_page_stride_bytes as i64,
                    p.cmp_stride as i32,
                    p.cmp_bt_stride as i32,
                    p.cmp_page_tokens as i32,
                    p.cmp_page_stride_bytes as i64,
                    if p.cmp_indices_are_global { 1 } else { 0 },
                    p.bmm1_scale,
                    stream.0,
                )
            },
            "dsv4_attn_sparse_mla_forward",
        )
    }

    /// Fused `sparse_mla_forward` + inverse GPT-J/YaRN RoPE epilogue (eliminates standalone
    /// `inv_rope` kernel launch and intermediate BF16 `o` round-trip across decode, verify, and prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_mla_forward_with_inv_rope(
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
        if p.num_tokens == 0 || p.local_heads == 0 {
            return Ok(());
        }
        if group_major && (heads_per_group == 0 || local_groups * heads_per_group != p.local_heads) {
            return Err(EngineError::TensorMismatch {
                tensor: "sparse_mla_forward_with_inv_rope".to_owned(),
                reason: format!(
                    "group_major requires local_groups ({local_groups}) * heads_per_group ({heads_per_group}) == local_heads ({})",
                    p.local_heads
                ),
            });
        }
        let has_cmp = !p.cmp_kv_cache.is_null() && !p.cmp_indices.is_null() && p.cmp_stride > 0;
        let req_splits = if p.num_splits == 0 {
            self.recommend_mla_splits(p.num_tokens, p.local_heads, has_cmp)
        } else {
            p.num_splits
        };
        let use_splits = if req_splits > 1
            && p.local_heads <= self.cfg.local_heads
            && p.num_tokens.saturating_mul(req_splits) <= self.partial_max_token_splits
        {
            req_splits
        } else {
            1
        };
        let freqs = self.inv_freq_for(compress_ratio);
        let hpg = if group_major {
            heads_per_group as i32
        } else {
            p.local_heads as i32
        };

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_sparse_mla_forward_with_inv_rope(
                    p.q.0,
                    p.swa_kv_cache.0,
                    p.swa_indices.0,
                    p.swa_lens.0,
                    p.cmp_kv_cache.0,
                    p.cmp_indices.0,
                    p.cmp_block_table.0,
                    p.token_to_req.0,
                    p.attn_sink.0,
                    self.partial_m_dev,
                    self.partial_l_dev,
                    self.partial_o_dev,
                    out_o_rot.0,
                    positions.0,
                    p.num_tokens as i32,
                    p.local_heads as i32,
                    hpg,
                    if group_major { 1 } else { 0 },
                    use_splits as i32,
                    p.swa_stride as i32,
                    p.swa_page_tokens as i32,
                    p.swa_page_stride_bytes as i64,
                    p.cmp_stride as i32,
                    p.cmp_bt_stride as i32,
                    p.cmp_page_tokens as i32,
                    p.cmp_page_stride_bytes as i64,
                    if p.cmp_indices_are_global { 1 } else { 0 },
                    p.bmm1_scale,
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_sparse_mla_forward_with_inv_rope",
        )
    }

    /// Test/benchmark-only A/B launcher toggling `multi_split_32h_min_tokens` and `prefetch_kv`
    /// with explicit split-K validation for paired cold-L2 measurements in one binary.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_mla_bench_variant_with_inv_rope(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        out_o_rot: DevicePtr,
        positions: DevicePtr,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
        multi_split_32h_min_tokens: usize,
        prefetch_kv: bool,
    ) -> Result<()> {
        if p.num_tokens == 0 || p.local_heads == 0 {
            return Ok(());
        }
        if group_major && (heads_per_group == 0 || local_groups * heads_per_group != p.local_heads) {
            return Err(EngineError::TensorMismatch {
                tensor: "sparse_mla_bench_variant_with_inv_rope".to_owned(),
                reason: format!(
                    "group_major requires local_groups ({local_groups}) * heads_per_group ({heads_per_group}) == local_heads ({})",
                    p.local_heads
                ),
            });
        }
        let has_cmp = !p.cmp_kv_cache.is_null() && !p.cmp_indices.is_null() && p.cmp_stride > 0;
        let use_splits = if p.num_splits == 0 {
            self.recommend_mla_splits(p.num_tokens, p.local_heads, has_cmp)
        } else {
            p.num_splits
        };
        if use_splits > 1
            && (p.local_heads > self.cfg.local_heads
                || p.num_tokens.saturating_mul(use_splits) > self.partial_max_token_splits)
        {
            return Err(EngineError::Capacity(format!(
                "sparse_mla_bench_variant_with_inv_rope: num_tokens={} * num_splits={} exceeds partial_max_token_splits={}",
                p.num_tokens, use_splits, self.partial_max_token_splits
            )));
        }
        let freqs = self.inv_freq_for(compress_ratio);
        let hpg = if group_major {
            heads_per_group as i32
        } else {
            p.local_heads as i32
        };

        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_sparse_mla_bench_variant_with_inv_rope(
                    p.q.0,
                    p.swa_kv_cache.0,
                    p.swa_indices.0,
                    p.swa_lens.0,
                    p.cmp_kv_cache.0,
                    p.cmp_indices.0,
                    p.cmp_block_table.0,
                    p.token_to_req.0,
                    p.attn_sink.0,
                    self.partial_m_dev,
                    self.partial_l_dev,
                    self.partial_o_dev,
                    out_o_rot.0,
                    positions.0,
                    p.num_tokens as i32,
                    p.local_heads as i32,
                    hpg,
                    if group_major { 1 } else { 0 },
                    use_splits as i32,
                    p.swa_stride as i32,
                    p.swa_page_tokens as i32,
                    p.swa_page_stride_bytes as i64,
                    p.cmp_stride as i32,
                    p.cmp_bt_stride as i32,
                    p.cmp_page_tokens as i32,
                    p.cmp_page_stride_bytes as i64,
                    if p.cmp_indices_are_global { 1 } else { 0 },
                    p.bmm1_scale,
                    freqs.as_ptr(),
                    multi_split_32h_min_tokens as i32,
                    if prefetch_kv { 1 } else { 0 },
                    stream.0,
                )
            },
            "dsv4_attn_sparse_mla_bench_variant_with_inv_rope",
        )
    }

    /// Inverse GPT-J/YaRN RoPE with explicit `compress_ratio` (selecting `compress_rope_theta`
    /// when `compress_ratio > 1`) and optional group-major transpose for grouped `wo_a`.
    #[allow(clippy::too_many_arguments)]
    pub fn inv_rope_with_ratio(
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
        if rows == 0 {
            return Ok(());
        }
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_inv_rope(
                    o.0,
                    positions.0,
                    out_o_rot.0,
                    rows as i32,
                    local_groups as i32,
                    heads_per_group as i32,
                    if group_major { 1 } else { 0 },
                    freqs.as_ptr(),
                    stream.0,
                )
            },
            "dsv4_attn_inv_rope",
        )
    }
}

impl Drop for CudaAttentionKernels {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::dsv4_attn_device_free(self.token_to_req_dev);
            let _ = ffi::dsv4_attn_device_free(self.swa_indices_dev);
            let _ = ffi::dsv4_attn_device_free(self.swa_lens_dev);
            let _ = ffi::dsv4_attn_device_free(self.is_valid_dev);
            let _ = ffi::dsv4_attn_device_free(self.vis_lens_dev);
            let _ = ffi::dsv4_attn_device_free(self.compressor_ring_dev);
            let _ = ffi::dsv4_attn_device_free(self.partial_m_dev);
            let _ = ffi::dsv4_attn_device_free(self.partial_l_dev);
            let _ = ffi::dsv4_attn_device_free(self.partial_o_dev);
            if let Ok(st) = self.dyn_state.lock() {
                let _ = ffi::dsv4_attn_device_free(st.logits_dev);
                let _ = ffi::dsv4_attn_device_free(st.cand_scores_dev);
                let _ = ffi::dsv4_attn_device_free(st.cand_ids_dev);
                let _ = ffi::dsv4_attn_device_free(st.cand_row_lens_dev);
                let _ = ffi::dsv4_attn_device_free(st.block_scores_dev);
                let _ = ffi::dsv4_attn_device_free(st.num_blocks_dev);
            }
        }
    }
}

impl AttentionKernels for CudaAttentionKernels {
    fn build_batched_swa_metadata(
        &self,
        stream: CudaStream,
        meta: &StepAttnMetadata,
    ) -> Result<()> {
        let target = SwaGroupTarget {
            slot_mapping: meta.slot_mapping,
            is_valid_token: DevicePtr(self.is_valid_dev),
            block_table: meta.block_tables,
            block_table_stride: self.cfg.block_table_stride,
            swa_indices: DevicePtr(self.swa_indices_dev),
            swa_indices_stride: self.cfg.swa_width(),
            swa_lens: DevicePtr(self.swa_lens_dev),
        };
        self.build_batched_swa_metadata_groups(
            stream,
            &[target],
            meta.cu_seqlens_q,
            meta.seq_lens,
            DevicePtr::NULL,
            meta.num_tokens,
            meta.num_reqs,
            meta.num_tokens,
            self.cfg.window_size,
            self.cfg.swa_width(),
            self.cfg.page_tokens,
            meta.is_causal,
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
        if meta.num_tokens == 0 {
            return Ok(());
        }
        // Record the active layer's compress_ratio so a subsequent `inv_rope` uses
        // the exact same rotary frequency schedule (`0` plain vs `>0` YaRN 160k).
        if let Ok(mut st) = self.dyn_state.lock() {
            st.ctx.layer_compress_ratio = compress_ratio;
        }
        let freqs = self.inv_freq_for(compress_ratio);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_rope_and_quant_swa_kv(
                    q.0,
                    kv.0,
                    positions.0,
                    meta.slot_mapping.0,
                    kv_cache.0,
                    meta.num_tokens as i32,
                    self.cfg.local_heads as i32,
                    self.cfg.page_tokens as i32,
                    self.cfg.kv_page_stride_bytes as i64,
                    freqs.as_ptr(),
                    if apply_q_norm { 1 } else { 0 },
                    q_norm_eps,
                    stream.0,
                )
            },
            "dsv4_attn_rope_and_quant_swa_kv",
        )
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
        self.rope_and_quant_swa_kv_with_q_norm(
            stream,
            q,
            kv,
            positions,
            kv_cache,
            meta,
            compress_ratio,
            false,
            0.0,
        )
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
        self.compress_kv_step_strided(
            stream,
            kv_latent,
            gate_logits,
            compressed_kv_cache,
            meta,
            compress_ratio,
            self.cfg.head_dim,
            self.cfg.head_dim,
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
        let ctx = {
            let st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
                op: "compress_kv_step_strided".to_owned(),
                code: -1,
                message: "mutex poisoned".to_owned(),
            })?;
            st.ctx
        };
        if ctx.positions.is_null() {
            return Err(EngineError::MissingField {
                field: "positions (call bind_compressed_context)".to_owned(),
            });
        }
        let kv_slot_mapping = if !ctx.compressed_slot_mapping.is_null() {
            ctx.compressed_slot_mapping
        } else if compress_ratio == 1 {
            meta.slot_mapping
        } else {
            return Err(EngineError::MissingField {
                field: "compressed_slot_mapping (required for compress_ratio > 1; call bind_compressed_context)".to_owned(),
            });
        };
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_attn_build_token_to_req(
                    meta.cu_seqlens_q.0,
                    meta.num_reqs as i32,
                    meta.num_tokens as i32,
                    self.token_to_req_dev,
                    stream.0,
                )
            },
            "dsv4_attn_build_token_to_req(compress)",
        )?;
        self.compress_kv_step_v4_strided(
            stream,
            &V4CompressorStepParams {
                kv_latent,
                gate_logits,
                ape: DevicePtr::NULL,
                positions: ctx.positions,
                token_to_req: DevicePtr(self.token_to_req_dev),
                state_slot_mapping: meta.slot_mapping,
                kv_slot_mapping,
                state_ring: DevicePtr(self.compressor_ring_dev),
                rms_norm_weight: ctx.rms_norm_weight,
                out_pre_rope_latent: ctx.out_pre_rope_latent,
                compressed_kv_cache,
                num_tokens: meta.num_tokens,
                compress_ratio,
                head_dim: self.cfg.head_dim,
                coff: 1,
                ring_capacity: self.cfg.compressor_ring_capacity,
                input_is_bf16: ctx.compressor_input_is_bf16,
                weight_is_bf16: ctx.rms_norm_weight_is_bf16,
                page_tokens: self.cfg.page_tokens,
                page_stride_bytes: self.cfg.kv_page_stride_bytes,
            },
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
        let ctx = {
            let st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
                op: "sparse_indexer_topk".to_owned(),
                code: -1,
                message: "mutex poisoned".to_owned(),
            })?;
            st.ctx
        };
        let cr = ctx.layer_compress_ratio.max(1);
        let max_seq_len = if ctx.indexer_max_seq_len > 0 {
            ctx.indexer_max_seq_len
        } else {
            self.cfg.max_model_len
        };
        let block_tables = if !ctx.compressed_block_tables.is_null() {
            ctx.compressed_block_tables
        } else if cr == 1 {
            meta.block_tables
        } else {
            return Err(EngineError::MissingField {
                field: "compressed_block_tables (required for compress_ratio > 1; call bind_compressed_context or sparse_indexer_topk_full)".to_owned(),
            });
        };
        let bt_stride = if ctx.compressed_block_table_stride > 0 {
            ctx.compressed_block_table_stride
        } else {
            self.cfg.block_table_stride
        };
        self.sparse_indexer_topk_full(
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
                k_page_tokens: self.cfg.indexer_page_tokens,
                k_page_stride_bytes: self.cfg.indexer_page_stride_bytes,
            },
        )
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
        let ctx = {
            let st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
                op: "sparse_mla_decode".to_owned(),
                code: -1,
                message: "mutex poisoned".to_owned(),
            })?;
            st.ctx
        };
        let is_dense_cmp =
            !compressed_kv_cache.is_null() && topk_indices.is_null() && !ctx.cmp_dense_lens.is_null();
        let has_cmp = (!compressed_kv_cache.is_null() && !topk_indices.is_null()) || is_dense_cmp;
        let cmp_block_table = if !has_cmp {
            DevicePtr::NULL
        } else if !ctx.compressed_block_tables.is_null() {
            ctx.compressed_block_tables
        } else if ctx.layer_compress_ratio <= 1 {
            meta.block_tables
        } else {
            return Err(EngineError::MissingField {
                field: "compressed_block_tables (required for compress_ratio > 1 sparse MLA; call bind_compressed_context or sparse_mla_forward)".to_owned(),
            });
        };
        let cmp_bt_stride = if ctx.compressed_block_table_stride > 0 {
            ctx.compressed_block_table_stride
        } else {
            self.cfg.block_table_stride
        };
        let cmp_page_tokens = if ctx.cmp_page_tokens > 0 {
            ctx.cmp_page_tokens
        } else {
            self.cfg.page_tokens
        };
        let cmp_page_stride_bytes = if ctx.cmp_page_stride_bytes > 0 {
            ctx.cmp_page_stride_bytes
        } else {
            cmp_page_tokens * SWA_KV_BYTES_PER_TOKEN
        };
        let cmp_stride = if is_dense_cmp {
            ctx.cmp_stride
        } else if has_cmp {
            if ctx.cmp_stride > 0 {
                ctx.cmp_stride
            } else {
                self.cfg.indexer_topk
            }
        } else {
            0
        };
        let num_splits = if meta.num_tokens <= 48 {
            self.recommend_mla_splits(meta.num_tokens, local_heads, has_cmp)
        } else {
            1
        };
        let bmm1_scale = (self.cfg.head_dim as f32).powf(-0.5);
        let params = SparseMlaParams {
            q,
            swa_kv_cache,
            swa_indices: DevicePtr(self.swa_indices_dev),
            swa_lens: DevicePtr(self.swa_lens_dev),
            swa_stride: self.cfg.swa_width(),
            swa_page_tokens: self.cfg.page_tokens,
            swa_page_stride_bytes: self.cfg.kv_page_stride_bytes,
            cmp_kv_cache: compressed_kv_cache,
            cmp_indices: topk_indices,
            cmp_block_table,
            token_to_req: DevicePtr(self.token_to_req_dev),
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
        };
        if is_dense_cmp {
            self.sparse_mla_forward_dense_cmp(stream, &params, ctx.cmp_dense_lens)
        } else {
            self.sparse_mla_forward(stream, &params)
        }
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
        let cr = self
            .dyn_state
            .lock()
            .map(|st| st.ctx.layer_compress_ratio)
            .unwrap_or(0);
        self.inv_rope_with_ratio(
            stream,
            o,
            positions,
            out_o_rot,
            rows,
            local_groups,
            heads_per_group,
            cr,
            false,
        )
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
        CudaAttentionKernels::inv_rope_with_ratio(
            self,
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
        CudaAttentionKernels::bind_compressed_context(self, ctx)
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
        CudaAttentionKernels::indexer_k_norm_rope_store(
            self,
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
        CudaAttentionKernels::indexer_q_rope_quant(
            self,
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
        CudaAttentionKernels::indexer_q_rope_quant_strided(
            self,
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
        CudaAttentionKernels::indexer_unpack_gathered_q_weights(
            self,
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

    fn compress_kv_step_v4(&self, stream: CudaStream, p: &V4CompressorStepParams) -> Result<()> {
        CudaAttentionKernels::compress_kv_step_v4(self, stream, p)
    }

    fn compress_kv_step_v4_strided(
        &self,
        stream: CudaStream,
        p: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        CudaAttentionKernels::compress_kv_step_v4_strided(
            self,
            stream,
            p,
            kv_row_stride,
            gate_row_stride,
        )
    }

    fn compress_kv_idx_cr128_fused(
        &self,
        stream: CudaStream,
        kv: &V4CompressorStepParams,
        idx: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        CudaAttentionKernels::compress_kv_idx_cr128_fused(
            self,
            stream,
            kv,
            idx,
            kv_row_stride,
            gate_row_stride,
        )
    }

    fn sparse_indexer_topk_full(&self, stream: CudaStream, p: &IndexerStepParams) -> Result<()> {
        CudaAttentionKernels::sparse_indexer_topk_full(self, stream, p)
    }

    fn sparse_mla_forward_dense_cmp(
        &self,
        stream: CudaStream,
        p: &SparseMlaParams,
        cmp_dense_lens: DevicePtr,
    ) -> Result<()> {
        CudaAttentionKernels::sparse_mla_forward_dense_cmp(self, stream, p, cmp_dense_lens)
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
        CudaAttentionKernels::sparse_mla_forward_dense_cmp_with_inv_rope(
            self,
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

    fn sparse_mla_forward(&self, stream: CudaStream, p: &SparseMlaParams) -> Result<()> {
        CudaAttentionKernels::sparse_mla_forward(self, stream, p)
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
        let ctx = {
            let st = self.dyn_state.lock().map_err(|_| EngineError::Cuda {
                op: "sparse_mla_decode_with_inv_rope".to_owned(),
                code: -1,
                message: "mutex poisoned".to_owned(),
            })?;
            st.ctx
        };
        let is_dense_cmp =
            !compressed_kv_cache.is_null() && topk_indices.is_null() && !ctx.cmp_dense_lens.is_null();
        let has_cmp = (!compressed_kv_cache.is_null() && !topk_indices.is_null()) || is_dense_cmp;
        let cmp_block_table = if !has_cmp {
            DevicePtr::NULL
        } else if !ctx.compressed_block_tables.is_null() {
            ctx.compressed_block_tables
        } else if ctx.layer_compress_ratio <= 1 {
            meta.block_tables
        } else {
            return Err(EngineError::MissingField {
                field: "compressed_block_tables (required for compress_ratio > 1 sparse MLA; call bind_compressed_context or sparse_mla_forward_with_inv_rope)".to_owned(),
            });
        };
        let cmp_bt_stride = if ctx.compressed_block_table_stride > 0 {
            ctx.compressed_block_table_stride
        } else {
            self.cfg.block_table_stride
        };
        let cmp_page_tokens = if ctx.cmp_page_tokens > 0 {
            ctx.cmp_page_tokens
        } else {
            self.cfg.page_tokens
        };
        let cmp_page_stride_bytes = if ctx.cmp_page_stride_bytes > 0 {
            ctx.cmp_page_stride_bytes
        } else {
            cmp_page_tokens * SWA_KV_BYTES_PER_TOKEN
        };
        let cmp_stride = if is_dense_cmp {
            ctx.cmp_stride
        } else if has_cmp {
            if ctx.cmp_stride > 0 {
                ctx.cmp_stride
            } else {
                self.cfg.indexer_topk
            }
        } else {
            0
        };
        let num_splits = if meta.num_tokens <= 48 {
            self.recommend_mla_splits(meta.num_tokens, local_heads, has_cmp)
        } else {
            1
        };
        let bmm1_scale = (self.cfg.head_dim as f32).powf(-0.5);
        let params = SparseMlaParams {
            q,
            swa_kv_cache,
            swa_indices: DevicePtr(self.swa_indices_dev),
            swa_lens: DevicePtr(self.swa_lens_dev),
            swa_stride: self.cfg.swa_width(),
            swa_page_tokens: self.cfg.page_tokens,
            swa_page_stride_bytes: self.cfg.kv_page_stride_bytes,
            cmp_kv_cache: compressed_kv_cache,
            cmp_indices: topk_indices,
            cmp_block_table,
            token_to_req: DevicePtr(self.token_to_req_dev),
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
        };
        if is_dense_cmp {
            CudaAttentionKernels::sparse_mla_forward_dense_cmp_with_inv_rope(
                self,
                stream,
                &params,
                ctx.cmp_dense_lens,
                out_o_rot,
                positions,
                local_groups,
                heads_per_group,
                compress_ratio,
                group_major,
            )
        } else {
            CudaAttentionKernels::sparse_mla_forward_with_inv_rope(
                self,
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
        CudaAttentionKernels::sparse_mla_forward_with_inv_rope(
            self,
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
}
