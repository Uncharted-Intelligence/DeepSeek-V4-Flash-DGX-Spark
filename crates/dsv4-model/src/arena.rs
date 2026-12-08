// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Preallocated static device scratch arenas (zero dynamic GPU allocation on hot path).
//!
//! Computes 256-byte aligned buffer slices grouped by execution stage, sized to cover both
//! the largest CUDA-graph row bucket and `max_rows`.

use dsv4_core::{DType, DevicePtr, EngineConfig, EngineError, ModelConfig, Result};

pub const ARENA_ALIGN_BYTES: usize = 256;
pub const MARKOV_RANK: usize = 256;
/// Packed per-request GPU Markov reduction slot: `[argmax_i32, max_f32, lse_f32, pad_u32]`
/// (16-byte aligned for zero-copy direct RoCE one-shot `all_gather_bytes`).
pub const MARKOV_REDUCE_SLOT_BYTES: usize = 16;
pub const NUM_AUX_TAPS: usize = 3;
/// Maximum rows held simultaneously in `lm_head_logits` / `lm_head_logits_full`.
/// Covers all decode/verify CUDA graph buckets (`<= 24`), normal final prefill (`1` row),
/// and 64-row streaming chunks for `prompt_logprobs` without allocating `[2048, 129280]` logits.
pub const DEFAULT_LM_HEAD_MAX_ROWS: usize = 64;

const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) / align * align
}

struct ArenaCursor {
    offset: OffsetCursor,
    base: DevicePtr,
}

impl ArenaCursor {
    fn new(base: DevicePtr) -> Self {
        Self {
            offset: OffsetCursor::new(),
            base,
        }
    }

    fn alloc(&mut self, bytes: usize) -> Result<DevicePtr> {
        Ok(self.base.offset_bytes(self.offset.alloc(bytes)?))
    }

    fn total_bytes(&self) -> usize {
        self.offset.total_bytes()
    }
}

struct OffsetCursor {
    offset: usize,
}

impl OffsetCursor {
    fn new() -> Self {
        Self { offset: 0 }
    }

    fn alloc(&mut self, bytes: usize) -> Result<usize> {
        let start = align_up(self.offset, ARENA_ALIGN_BYTES);
        let end = start
            .checked_add(bytes.max(ARENA_ALIGN_BYTES))
            .ok_or_else(|| EngineError::Capacity("scratch arena byte size overflow".to_owned()))?;
        self.offset = end;
        Ok(start)
    }

    fn total_bytes(&self) -> usize {
        align_up(self.offset, ARENA_ALIGN_BYTES)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ArenaDims {
    pub max_rows: usize,
    pub draft_max_rows: usize,
    /// Row capacity of `aux_hidden_concat`, `draft_main_x`, and `draft_main_normed`.
    pub aux_max_rows: usize,
    /// Row capacity of `lm_head_logits` and `lm_head_logits_full` (`>= 64`).
    pub lm_head_max_rows: usize,
    pub max_reqs: usize,
    pub max_spec_tokens: usize,
}

impl ArenaDims {
    fn compute(
        model: &ModelConfig,
        engine: &EngineConfig,
        max_rows: usize,
        max_spec_tokens: usize,
        max_verify_rows_cap: Option<usize>,
    ) -> Self {
        let max_reqs = engine.max_num_seqs.max(1);
        let max_spec = max_spec_tokens.max(1);
        let max_graph_bucket = engine.decode_graph_sizes.iter().copied().max().unwrap_or(1);
        let unbounded_draft_rows = max_reqs.saturating_mul(max_spec);
        let unbounded_verify_rows = max_reqs.saturating_mul(max_spec.saturating_add(1));
        let (draft_raw_rows, verify_max_rows) = match max_verify_rows_cap {
            Some(cap) => {
                let eff_cap = cap.max(max_reqs).max(max_spec);
                (
                    unbounded_draft_rows.min(eff_cap),
                    unbounded_verify_rows.min(eff_cap),
                )
            }
            None => (unbounded_draft_rows, unbounded_verify_rows),
        };
        let draft_bucket = engine
            .decode_graph_sizes
            .iter()
            .copied()
            .filter(|&b| b >= draft_raw_rows)
            .min()
            .unwrap_or(draft_raw_rows);
        let draft_max_rows = draft_raw_rows.max(draft_bucket);
        let max_rows = max_rows
            .max(max_graph_bucket)
            .max(draft_max_rows)
            .max(verify_max_rows);
        let base_aux = model
            .sliding_window
            .saturating_add(2 * dsv4_core::SWA_PAGE_TOKENS)
            .max(max_graph_bucket)
            .max(draft_max_rows)
            .max(verify_max_rows);
        let aux_max_rows = base_aux
            .max(max_reqs.saturating_mul(model.sliding_window))
            .min(max_rows)
            .max(1);
        let lm_head_max_rows = DEFAULT_LM_HEAD_MAX_ROWS
            .max(max_graph_bucket)
            .max(draft_max_rows)
            .max(verify_max_rows);
        Self {
            max_rows,
            draft_max_rows,
            aux_max_rows,
            lm_head_max_rows,
            max_reqs,
            max_spec_tokens: max_spec,
        }
    }
}

/// Graph-persistent step input buffers (`input_ids .. compressed_slot_mapping` form a contiguous
/// pinned-H2D control slab uploaded in one memcpy per step).
#[derive(Debug, Clone)]
pub struct StepInputBuffers {
    pub input_ids: DevicePtr,
    pub positions: DevicePtr,
    pub padding_mask: DevicePtr,
    pub suppress_eos: DevicePtr,
    pub cu_seqlens_q: DevicePtr,
    pub seq_lens: DevicePtr,
    /// Per-token persistent request/ring slot (`[max_rows]` I32) for `cr > 1` compressor state rings.
    pub token_to_req: DevicePtr,
    pub slot_mapping: DevicePtr,
    /// Compressed `cr == 128` KV/indexer slot mapping (`[max_rows]` I64).
    pub cr1_slot_mapping: DevicePtr,
    /// Compressed KV & indexer slot mapping (`[max_rows]` I64) for `cr == 4`.
    pub compressed_slot_mapping: DevicePtr,
    pub block_tables: DevicePtr,
    /// Paged compressed KV & indexer block tables (`[max_reqs, max_blocks_per_seq]` I32).
    pub compressed_block_tables: DevicePtr,
    /// Paged C128 compressed KV block tables (`[max_reqs, (max_blocks_per_seq / 2).max(1)]` I32).
    pub c128_block_tables: DevicePtr,
    /// Per-token visible C128 compressed KV length (`[max_rows]` I32).
    pub c128_dense_lens: DevicePtr,
    pub candidate_blocks: DevicePtr,
}

impl StepInputBuffers {
    fn layout(c: &mut ArenaCursor, model: &ModelConfig, engine: &EngineConfig, dims: &ArenaDims) -> Result<Self> {
        let i32b = DType::I32.byte_size();
        let i64b = DType::I64.byte_size();
        let max_rows = dims.max_rows;
        let max_reqs = dims.max_reqs;
        let max_blocks_per_seq = engine.max_model_len.div_ceil(dsv4_core::SWA_PAGE_TOKENS);
        let c128_bt_stride = (max_blocks_per_seq / 2).max(1);

        // Keep `input_ids .. compressed_slot_mapping` contiguous for `PinnedControlSlab`.
        Ok(Self {
            input_ids: c.alloc(max_rows * i64b)?,
            positions: c.alloc(max_rows * i64b)?,
            padding_mask: c.alloc(max_rows)?,
            suppress_eos: c.alloc(max_rows)?,
            cu_seqlens_q: c.alloc((max_reqs + 1) * i32b)?,
            seq_lens: c.alloc(max_reqs * i32b)?,
            token_to_req: c.alloc(max_rows * i32b)?,
            slot_mapping: c.alloc(max_rows * i64b)?,
            cr1_slot_mapping: c.alloc(max_rows * i64b)?,
            compressed_slot_mapping: c.alloc(max_rows * i64b)?,
            block_tables: c.alloc(max_reqs * max_blocks_per_seq * i32b)?,
            compressed_block_tables: c.alloc(max_reqs * max_blocks_per_seq * i32b)?,
            c128_block_tables: c.alloc(max_reqs * c128_bt_stride * i32b)?,
            c128_dense_lens: c.alloc(max_rows * i32b)?,
            candidate_blocks: c.alloc(max_rows * model.candidate_topk_blocks * i32b)?,
        })
    }
}

/// Double-buffered mHC mixes, residual streams, and layer IO buffers.
#[derive(Debug, Clone)]
pub struct BackboneBuffers {
    pub embed_out: DevicePtr,
    pub residual_hc_a: DevicePtr,
    pub residual_hc_b: DevicePtr,
    pub mhc_comb: DevicePtr,
    pub mhc_comb_next: DevicePtr,
    pub mhc_post: DevicePtr,
    pub mhc_post_next: DevicePtr,
    pub mhc_pre: DevicePtr,
    pub mhc_pre_next: DevicePtr,
    /// Constant `[max_rows, hc_mult, hc_mult]` FP32 identity matrix uploaded once at startup.
    pub mhc_identity_comb: DevicePtr,
    /// Constant `[max_rows, hc_mult]` FP32 zeros for pure collapse+RMSNorm after broadcast.
    pub mhc_zero_post: DevicePtr,
    /// Rank-local TP=2 partial mHC mixes `[max_rows, MHC_TP2_PART_STRIDE]` FP32.
    pub mhc_part: DevicePtr,
    pub layer_input: DevicePtr,
    pub sublayer_out: DevicePtr,
}

impl BackboneBuffers {
    fn layout(c: &mut ArenaCursor, model: &ModelConfig, dims: &ArenaDims) -> Result<Self> {
        let bf16 = DType::Bf16.byte_size();
        let f32b = DType::F32.byte_size();
        let max_rows = dims.max_rows;
        let h = model.hidden_size;
        let mhc_comb_bytes = max_rows * model.hc_mult * model.hc_mult * f32b;
        let mhc_post_bytes = max_rows * model.hc_mult * f32b;

        let residual_hc_a = c.alloc(max_rows * model.hc_mult * h * bf16)?;
        let residual_hc_b = c.alloc(max_rows * model.hc_mult * h * bf16)?;
        let mhc_comb = c.alloc(mhc_comb_bytes)?;
        let mhc_comb_next = c.alloc(mhc_comb_bytes)?;
        let mhc_post = c.alloc(mhc_post_bytes)?;
        let mhc_post_next = c.alloc(mhc_post_bytes)?;
        let mhc_pre = c.alloc(mhc_post_bytes)?;
        let mhc_pre_next = c.alloc(mhc_post_bytes)?;
        let mhc_identity_comb = c.alloc(mhc_comb_bytes)?;
        let mhc_zero_post = c.alloc(mhc_post_bytes)?;
        let mhc_part = c.alloc(max_rows * dsv4_exl3::MHC_TP2_PART_STRIDE * f32b)?;
        let layer_input = c.alloc(max_rows * h * bf16)?;
        let sublayer_out = c.alloc(max_rows * h * bf16)?;

        Ok(Self {
            // `embed_out` is only live before L0/MTP-0 broadcast (disjoint from `sublayer_out`).
            embed_out: sublayer_out,
            residual_hc_a,
            residual_hc_b,
            mhc_comb,
            mhc_comb_next,
            mhc_post,
            mhc_post_next,
            mhc_pre,
            mhc_pre_next,
            mhc_identity_comb,
            mhc_zero_post,
            mhc_part,
            layer_input,
            sublayer_out,
        })
    }
}

/// Attention, compressor, and sparse indexer scratch buffers (aliasing the shared-expert FFN
/// region where their lifetimes are disjoint).
#[derive(Debug, Clone)]
pub struct AttentionBuffers {
    pub qkv_packed: DevicePtr,
    pub qr: DevicePtr,
    pub qr_normed: DevicePtr,
    pub kv_latent: DevicePtr,
    pub kv_normed: DevicePtr,
    pub q: DevicePtr,
    pub o: DevicePtr,
    pub o_rot: DevicePtr,
    pub wo_a_out: DevicePtr,
    pub comp_fused_f32: DevicePtr,
    pub comp_tp_local_f32: DevicePtr,
    pub comp_latent_f32: DevicePtr,
    pub comp_gate_f32: DevicePtr,
    pub comp_pre_rope_latent_bf16: DevicePtr,
    pub idx_weights: DevicePtr,
    pub idx_weights_f32: DevicePtr,
    pub idx_k_bf16: DevicePtr,
    pub idx_q_bf16: DevicePtr,
    pub idx_q_fp8: DevicePtr,
    pub idx_q_packed_local: DevicePtr,
    pub idx_q_packed_gathered: DevicePtr,
    pub topk_indices: DevicePtr,
    pub idx_comp_latent_f32: DevicePtr,
    pub idx_comp_gate_f32: DevicePtr,
}

/// MoE router and shared-expert dense FFN scratch buffers.
#[derive(Debug, Clone)]
pub struct MoeBuffers {
    pub router_ids: DevicePtr,
    pub router_weights: DevicePtr,
    pub shared_gate_up_bf16: DevicePtr,
    pub shared_out_bf16: DevicePtr,
}

fn layout_attn_and_moe(
    c: &mut ArenaCursor,
    model: &ModelConfig,
    dims: &ArenaDims,
    tp_size: usize,
) -> Result<(AttentionBuffers, MoeBuffers)> {
    let bf16 = DType::Bf16.byte_size();
    let f32b = DType::F32.byte_size();
    let i32b = DType::I32.byte_size();
    let max_rows = dims.max_rows;
    let h = model.hidden_size;
    let local_heads = model.local_attention_heads(tp_size)?;
    let local_o_groups = model.local_o_groups(tp_size)?;

    let mut attn_c = OffsetCursor::new();
    let q_off = attn_c.alloc(max_rows * local_heads * model.head_dim * bf16)?;
    let idx_local_heads = model.index_n_heads.div_ceil(tp_size);
    let idx_packed_shard_bytes = align_up(
        max_rows * idx_local_heads * (model.index_head_dim + f32b),
        ARENA_ALIGN_BYTES,
    );
    let idx_packed_total_bytes = if tp_size > 1 {
        idx_packed_shard_bytes + align_up(tp_size * idx_packed_shard_bytes, ARENA_ALIGN_BYTES)
    } else {
        0
    };
    let o_rot_off =
        attn_c.alloc((max_rows * local_heads * model.head_dim * bf16).max(idx_packed_total_bytes))?;
    let extra_comp_cols = 2 * model.head_dim + 2 * model.index_head_dim;
    let qkv_packed_off =
        attn_c.alloc(max_rows * (model.q_lora_rank + model.head_dim + extra_comp_cols) * bf16)?;
    let qr_off = attn_c.alloc(max_rows * model.q_lora_rank * bf16)?;
    let qr_normed_off = attn_c.alloc(max_rows * model.q_lora_rank * bf16)?;
    let kv_latent_off = attn_c.alloc(max_rows * model.head_dim * bf16)?;
    let kv_normed_off = attn_c.alloc(max_rows * model.head_dim * bf16)?;
    let wo_a_out_off = attn_c.alloc(max_rows * local_o_groups * model.o_lora_rank * bf16)?;
    let idx_q_bf16_off = attn_c.alloc(max_rows * model.index_n_heads * model.index_head_dim * bf16)?;
    let idx_q_fp8_off = attn_c.alloc(max_rows * model.index_n_heads * model.index_head_dim)?;

    let inter_local = model.moe_intermediate_size.div_ceil(tp_size);
    let shared_gate_up_bytes = align_up(max_rows * (2 * inter_local).max(h) * bf16, ARENA_ALIGN_BYTES);
    let shared_total_bytes = shared_gate_up_bytes.saturating_add(align_up(max_rows * h * bf16, ARENA_ALIGN_BYTES));

    let union = c.alloc(attn_c.total_bytes().max(shared_total_bytes))?;
    let o_rot = union.offset_bytes(o_rot_off);

    let v4_comp_local_cols = 2 * model.head_dim + 2 * model.index_head_dim;
    let comp_fused_f32 = c.alloc(max_rows * tp_size * v4_comp_local_cols * f32b)?;
    let comp_tp_local_f32 = c.alloc(max_rows * v4_comp_local_cols * f32b)?;

    let attn = AttentionBuffers {
        qkv_packed: union.offset_bytes(qkv_packed_off),
        qr: union.offset_bytes(qr_off),
        qr_normed: union.offset_bytes(qr_normed_off),
        kv_latent: union.offset_bytes(kv_latent_off),
        kv_normed: union.offset_bytes(kv_normed_off),
        q: union.offset_bytes(q_off),
        o: o_rot,
        o_rot,
        wo_a_out: union.offset_bytes(wo_a_out_off),
        comp_fused_f32,
        comp_tp_local_f32,
        comp_latent_f32: comp_fused_f32,
        comp_gate_f32: comp_fused_f32.offset_bytes(max_rows * model.head_dim * f32b),
        comp_pre_rope_latent_bf16: c.alloc(max_rows * model.head_dim * bf16)?,
        idx_weights: c.alloc(max_rows * model.index_n_heads * bf16)?,
        idx_weights_f32: c.alloc(max_rows * model.index_n_heads * f32b)?,
        idx_k_bf16: c.alloc(max_rows * model.index_head_dim * bf16)?,
        idx_q_bf16: union.offset_bytes(idx_q_bf16_off),
        idx_q_fp8: union.offset_bytes(idx_q_fp8_off),
        idx_q_packed_local: o_rot,
        idx_q_packed_gathered: if tp_size > 1 {
            o_rot.offset_bytes(idx_packed_shard_bytes)
        } else {
            o_rot
        },
        topk_indices: c.alloc(max_rows * model.index_topk * i32b)?,
        idx_comp_latent_f32: c.alloc(max_rows * model.index_head_dim * f32b)?,
        idx_comp_gate_f32: c.alloc(max_rows * model.index_head_dim * f32b)?,
    };

    let moe = MoeBuffers {
        router_ids: c.alloc(max_rows * model.num_experts_per_tok * i32b)?,
        router_weights: c.alloc(max_rows * model.num_experts_per_tok * f32b)?,
        shared_gate_up_bf16: union,
        shared_out_bf16: union.offset_bytes(shared_gate_up_bytes),
    };

    Ok((attn, moe))
}

/// Target exit, auxiliary hidden taps, and LM head logits buffers.
#[derive(Debug, Clone)]
pub struct HeadBuffers {
    pub aux_hidden_taps: [DevicePtr; NUM_AUX_TAPS],
    pub aux_hidden_concat: DevicePtr,
    pub final_hidden: DevicePtr,
    pub lm_head_logits: DevicePtr,
    pub lm_head_logits_full: DevicePtr,
    pub argmax_out: DevicePtr,
}

impl HeadBuffers {
    fn layout(
        c: &mut ArenaCursor,
        model: &ModelConfig,
        dims: &ArenaDims,
        tp_size: usize,
        final_hidden: DevicePtr,
    ) -> Result<Self> {
        let bf16 = DType::Bf16.byte_size();
        let i32b = DType::I32.byte_size();
        let h = model.hidden_size;
        let local_vocab = model.vocab_size.div_ceil(tp_size);

        let aux_hidden_concat = c.alloc(dims.aux_max_rows * NUM_AUX_TAPS * h * bf16)?;
        let tap_stride_bytes = dims.aux_max_rows * h * bf16;
        let aux_hidden_taps = [
            aux_hidden_concat,
            aux_hidden_concat.offset_bytes(tap_stride_bytes),
            aux_hidden_concat.offset_bytes(2 * tap_stride_bytes),
        ];

        Ok(Self {
            aux_hidden_taps,
            aux_hidden_concat,
            final_hidden,
            lm_head_logits: c.alloc(dims.lm_head_max_rows * local_vocab * bf16)?,
            lm_head_logits_full: c.alloc(dims.lm_head_max_rows * tp_size * local_vocab * bf16)?,
            argmax_out: c.alloc(dims.max_rows * i32b)?,
        })
    }
}

/// DSpark MTP drafter scratch, contiguous H2D control slab, and contiguous D2H readback slab.
#[derive(Debug, Clone)]
pub struct DrafterBuffers {
    pub main_x: DevicePtr,
    pub main_normed: DevicePtr,
    pub head_hidden: DevicePtr,
    pub base_logits: DevicePtr,
    pub markov_bias: DevicePtr,
    pub markov_reduce_local: DevicePtr,
    pub markov_reduce_gather: DevicePtr,
    // Contiguous H2D slab (`markov_embed .. req_row_offsets`)
    pub markov_embed: DevicePtr,
    pub anchor_tokens: DevicePtr,
    pub req_n_spec: DevicePtr,
    pub req_row_offsets: DevicePtr,
    // Contiguous D2H slab (`out_tokens .. out_log_q_max`)
    pub out_tokens: DevicePtr,
    pub out_log_q_max: DevicePtr,
    pub logq: DevicePtr,
    pub cap_local: DevicePtr,
    pub cap_gather: DevicePtr,
    pub cap_agreed: DevicePtr,
}

impl DrafterBuffers {
    fn layout(c: &mut ArenaCursor, model: &ModelConfig, dims: &ArenaDims, tp_size: usize) -> Result<Self> {
        let bf16 = DType::Bf16.byte_size();
        let f32b = DType::F32.byte_size();
        let i32b = DType::I32.byte_size();
        let h = model.hidden_size;
        let local_vocab = model.vocab_size.div_ceil(tp_size);
        let max_reqs = dims.max_reqs;
        let max_spec = dims.max_spec_tokens;

        Ok(Self {
            main_x: c.alloc(dims.aux_max_rows * h * bf16)?,
            main_normed: c.alloc(dims.aux_max_rows * h * bf16)?,
            head_hidden: c.alloc(dims.draft_max_rows * h * bf16)?,
            base_logits: c.alloc(dims.draft_max_rows * local_vocab * bf16)?,
            markov_bias: c.alloc(max_reqs * local_vocab * bf16)?,
            markov_reduce_local: c.alloc(max_reqs * MARKOV_REDUCE_SLOT_BYTES)?,
            markov_reduce_gather: c.alloc(tp_size * max_reqs * MARKOV_REDUCE_SLOT_BYTES)?,
            markov_embed: c.alloc(max_reqs * MARKOV_RANK * bf16)?,
            anchor_tokens: c.alloc(max_reqs * i32b)?,
            req_n_spec: c.alloc(max_reqs * i32b)?,
            req_row_offsets: c.alloc(max_reqs * i32b)?,
            out_tokens: c.alloc(max_reqs * max_spec * i32b)?,
            out_log_q_max: c.alloc(max_reqs * max_spec * f32b)?,
            logq: c.alloc(max_reqs * max_spec * f32b)?,
            cap_local: c.alloc(max_reqs * i32b)?,
            cap_gather: c.alloc(tp_size * max_reqs * i32b)?,
            cap_agreed: c.alloc(max_reqs * i32b)?,
        })
    }
}

/// Static device-pointer view over one contiguous preallocated arena buffer.
#[derive(Debug, Clone)]
pub struct ScratchArena {
    pub dims: ArenaDims,
    pub device_base: DevicePtr,
    pub device_bytes: usize,
    pub inputs: StepInputBuffers,
    pub backbone: BackboneBuffers,
    pub attn: AttentionBuffers,
    pub moe: MoeBuffers,
    pub head: HeadBuffers,
    pub draft: DrafterBuffers,
}

impl ScratchArena {
    /// Lay out every scratch buffer from `device_base` for `max_rows` tokens.
    pub fn plan(
        model: &ModelConfig,
        engine: &EngineConfig,
        max_rows: usize,
        max_spec_tokens: usize,
        device_base: DevicePtr,
    ) -> Result<Self> {
        Self::plan_with_verify_cap(model, engine, max_rows, max_spec_tokens, None, device_base)
    }

    /// Lay out every scratch buffer from `device_base`, optionally bounding verify/draft rows.
    pub fn plan_with_verify_cap(
        model: &ModelConfig,
        engine: &EngineConfig,
        max_rows: usize,
        max_spec_tokens: usize,
        max_verify_rows_cap: Option<usize>,
        device_base: DevicePtr,
    ) -> Result<Self> {
        model.validate()?;
        let dims = ArenaDims::compute(model, engine, max_rows, max_spec_tokens, max_verify_rows_cap);
        let tp_size = engine.tp_size.max(1);
        let mut c = ArenaCursor::new(device_base);

        let inputs = StepInputBuffers::layout(&mut c, model, engine, &dims)?;
        let backbone = BackboneBuffers::layout(&mut c, model, &dims)?;
        let (attn, moe) = layout_attn_and_moe(&mut c, model, &dims, tp_size)?;
        let head = HeadBuffers::layout(&mut c, model, &dims, tp_size, backbone.layer_input)?;
        let draft = DrafterBuffers::layout(&mut c, model, &dims, tp_size)?;

        Ok(Self {
            dims,
            device_base,
            device_bytes: c.total_bytes(),
            inputs,
            backbone,
            attn,
            moe,
            head,
            draft,
        })
    }

    /// Builds the one-time startup host buffer (`[max_rows, hc_mult, hc_mult]` FP32 identity
    /// matrices) to copy into `self.backbone.mhc_identity_comb` after allocating the arena.
    pub fn init_identity_mhc_host(max_rows: usize, hc_mult: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; max_rows * hc_mult * hc_mult];
        for r in 0..max_rows {
            let base = r * hc_mult * hc_mult;
            for i in 0..hc_mult {
                out[base + i * hc_mult + i] = 1.0;
            }
        }
        out
    }
}
