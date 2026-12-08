// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::ffi;
use dsv4_core::{DevicePtr, EngineError, Result};

/// Arguments for the single-launch persistent TP-sharded greedy DSV4 Markov walk
/// (`CommBackend::markov_walk_greedy`), supporting uniform or ragged (`EdgeAgent`) per-req `k_r`
/// and optional Stage-B FP8 E4M3 L2-resident `markov_head_weights`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkovWalkArgs {
    /// TP-sharded base logits `[sum(k_r), local_vocab]` BF16.
    pub base_logits_bf16: DevicePtr,
    /// Optional precomputed step-0 Markov bias `[num_reqs, local_vocab]` BF16 (`DevicePtr::NULL`
    /// computes step 0 inline from `anchor_tokens_dev`).
    pub step0_bias_bf16: DevicePtr,
    /// Per-request anchor token IDs `[num_reqs]` `u32`.
    pub anchor_tokens_dev: DevicePtr,
    /// GPU-resident Markov embedding table `[vocab_size, markov_rank]` BF16.
    pub markov_embed_bf16: DevicePtr,
    /// TP-sharded Markov head `[local_vocab, markov_rank]` (BF16 when `markov_head_scales` is NULL,
    /// FP8 E4M3 when `markov_head_scales` is non-NULL).
    pub markov_head_weights: DevicePtr,
    /// Optional per-row FP32 dequant scales `[local_vocab]` for Stage-B FP8/INT4 Markov head.
    pub markov_head_scales: DevicePtr,
    /// When `true` (and `markov_head_scales` is non-NULL), `markov_head_weights` is packed symmetric INT4.
    pub markov_head_int4: bool,
    /// Optional per-request draft length `[num_reqs]` `i32` (`DevicePtr::NULL` => uniform `max_n_spec`).
    pub req_n_spec_dev: DevicePtr,
    /// Optional per-request row start offset in `base_logits_bf16` `[num_reqs]` `i32`
    /// (`DevicePtr::NULL` => `r * max_n_spec`).
    pub req_row_offsets_dev: DevicePtr,
    /// Output drafted token IDs `[num_reqs * max_n_spec]` `u32` (bit-identical across all TP ranks).
    pub out_tokens_dev: DevicePtr,
    /// Output `log(q_max)` `[num_reqs * max_n_spec]` `f32` (bit-identical across all TP ranks so
    /// CPU `ConfGateConfig::compute_batch_caps` agrees deterministically with zero extra broadcast).
    pub out_log_q_max_dev: DevicePtr,
    pub num_reqs: usize,
    pub max_n_spec: usize,
    pub markov_rank: usize,
    pub vocab_size: usize,
    pub vocab_offset: usize,
    pub local_vocab: usize,
    /// Maximum total verify rows (`sum_r (1 + cap_r) <= max_total_verify_rows`, default `24`).
    pub max_total_verify_rows: i32,
}

impl Default for MarkovWalkArgs {
    fn default() -> Self {
        Self {
            base_logits_bf16: DevicePtr::NULL,
            step0_bias_bf16: DevicePtr::NULL,
            anchor_tokens_dev: DevicePtr::NULL,
            markov_embed_bf16: DevicePtr::NULL,
            markov_head_weights: DevicePtr::NULL,
            markov_head_scales: DevicePtr::NULL,
            markov_head_int4: false,
            req_n_spec_dev: DevicePtr::NULL,
            req_row_offsets_dev: DevicePtr::NULL,
            out_tokens_dev: DevicePtr::NULL,
            out_log_q_max_dev: DevicePtr::NULL,
            num_reqs: 0,
            max_n_spec: 0,
            markov_rank: 0,
            vocab_size: 0,
            vocab_offset: 0,
            local_vocab: 0,
            max_total_verify_rows: 24,
        }
    }
}

/// Arguments for fused one-shot TP RoCE BF16 all-reduce + mHC post+collapse+RMSNorm
/// (`CommBackend::all_reduce_mhc_post_collapse_norm`, `H == 5120`, `hc_mult == 4`, `rows <= 32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AllReduceMhcArgs {
    /// Rank-local BF16 sublayer output `[rows, hidden]` (`arena.sublayer_out`).
    pub x_bf16: DevicePtr,
    /// Current 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_cur`).
    pub residual_bf16: DevicePtr,
    /// mHC combine matrix `[rows, hc_mult, hc_mult]` FP32 (`comb_cur`).
    pub comb_f32: DevicePtr,
    /// mHC post weights `[rows, hc_mult]` FP32 (`post_cur`).
    pub post_f32: DevicePtr,
    /// mHC pre weights `[rows, hc_mult]` FP32 (`pre_cur`).
    pub pre_f32: DevicePtr,
    /// Target RMSNorm weight `[hidden]` BF16 (`next_norm_w`).
    pub norm_w_bf16: DevicePtr,
    /// Output updated 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_next`, must not alias `residual_bf16`).
    pub residual_out_bf16: DevicePtr,
    /// Output collapsed+normed BF16 hidden `[rows, hidden]` (`layer_input` / `final_hidden`).
    pub layer_input_bf16: DevicePtr,
    pub rows: usize,
    pub hidden: usize,
    pub hc_mult: usize,
    pub eps: f32,
}

/// Inputs for single-launch fused BF16 sublayer all-reduce + unshifted mHC post residual update
/// (`res_next = comb @ res_cur + post * AR(x_bf16)`), used on V4 Flash decode/verify.
#[derive(Debug, Clone, Copy)]
pub struct AllReduceMhcPostUpdateArgs {
    pub x_bf16: DevicePtr,
    pub residual_bf16: DevicePtr,
    pub comb_f32: DevicePtr,
    pub post_f32: DevicePtr,
    pub residual_out_bf16: DevicePtr,
    pub rows: usize,
    pub hidden: usize,
    pub hc_mult: usize,
}

/// Arguments for fused one-shot TP=2 RoCE BF16 all-reduce + piggybacked partial-mHC reduction
/// + in-SMEM 16-lane Sinkhorn-Knopp finalize + mHC post+collapse+RMSNorm
/// (`CommBackend::all_reduce_mhc_piggyback_post_collapse_norm`, `H == 5120`, `hc_mult == 4`, `rows <= 32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AllReduceMhcPiggybackArgs {
    /// Rank-local BF16 sublayer output `[rows, hidden]` (`arena.sublayer_out`).
    pub x_bf16: DevicePtr,
    /// Current 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_cur`).
    pub residual_bf16: DevicePtr,
    /// Rank-local partial mHC mixes `[rows, 28]` FP32 (`[0..23]` partial dots, `[24]` partial sqrsum,
    /// `[25..27] = 0.0f` for 16B alignment).
    pub mhc_part_f32: DevicePtr,
    /// mHC scale vector `[3]` FP32 (`hc_{attn,ffn}_scale`).
    pub hc_scale_f32: DevicePtr,
    /// mHC bias vector `[24]` FP32 (`hc_{attn,ffn}_base`).
    pub hc_base_f32: DevicePtr,
    /// Target RMSNorm weight `[hidden]` BF16 (`next_norm_w`).
    pub norm_w_bf16: DevicePtr,
    /// Output updated 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_next`, must not alias `residual_bf16`).
    pub residual_out_bf16: DevicePtr,
    /// Output collapsed+normed BF16 hidden `[rows, hidden]` (`layer_input` / `final_hidden`).
    pub layer_input_bf16: DevicePtr,
    pub rows: usize,
    pub hidden: usize,
    pub hc_mult: usize,
    pub eps: f32,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub hc_post_alpha: f32,
    pub sinkhorn_iters: usize,
}

/// Arguments for single-launch 4-slot 2-in-flight pipelined prefill RoCE BF16 all-reduce +
/// mHC post+collapse+RMSNorm (+ optional next-sublayer mixes: replicated `[24, 4*H]` Sinkhorn
/// when `!fn_tp_sharded`, or TP=2 half-width `[24, 2*H]` partials `[rows, 28]` FP32 into
/// `out_mhc_part_f32` when `fn_tp_sharded`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AllReduceMhcPrefillArgs {
    /// Rank-local BF16 sublayer output `[rows, hidden]` (`arena.sublayer_out`).
    pub x_bf16: DevicePtr,
    /// Current 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_cur`).
    pub residual_bf16: DevicePtr,
    /// Current mHC combine matrices `[rows, hc_mult, hc_mult]` FP32 (`comb_cur`).
    pub comb_f32: DevicePtr,
    /// Current mHC post scales `[rows, hc_mult]` FP32 (`post_cur`).
    pub post_f32: DevicePtr,
    /// Current mHC pre weights `[rows, hc_mult]` FP32 (`pre_cur`).
    pub pre_f32: DevicePtr,
    /// Target RMSNorm weight `[hidden]` BF16 (`next_norm_w`).
    pub norm_w_bf16: DevicePtr,
    /// Output updated 4-stream BF16 residual `[rows, hc_mult, hidden]` (`res_next`, must not alias `residual_bf16`).
    pub residual_out_bf16: DevicePtr,
    /// Output collapsed+normed BF16 hidden `[rows, hidden]` (`layer_input` / `final_hidden`).
    pub layer_input_bf16: DevicePtr,
    /// Optional next-sublayer `hc_fn` weight (`[24, 4*H]` when `!fn_tp_sharded`, `[24, 2*H]` when
    /// `fn_tp_sharded`, or `DevicePtr::NULL` for L39 exit to skip next-mix computation).
    pub hc_fn_f32: DevicePtr,
    /// Next-sublayer `hc_scale` `[3]` FP32 (required when `!hc_fn_f32.is_null() && !fn_tp_sharded`).
    pub hc_scale_f32: DevicePtr,
    /// Next-sublayer `hc_base` `[24]` FP32 (required when `!hc_fn_f32.is_null() && !fn_tp_sharded`).
    pub hc_base_f32: DevicePtr,
    /// Output next-sublayer `pre` `[rows, 4]` FP32 (required when `!hc_fn_f32.is_null() && !fn_tp_sharded`).
    pub out_pre_f32: DevicePtr,
    /// Output next-sublayer `post` `[rows, 4]` FP32 (required when `!hc_fn_f32.is_null() && !fn_tp_sharded`).
    pub out_post_f32: DevicePtr,
    /// Output next-sublayer `comb` `[rows, 16]` FP32 (required when `!hc_fn_f32.is_null() && !fn_tp_sharded`).
    pub out_comb_f32: DevicePtr,
    /// Output TP=2 partial mixes `[rows, 28]` FP32 (required 16B-aligned when `!hc_fn_f32.is_null() && fn_tp_sharded`).
    pub out_mhc_part_f32: DevicePtr,
    /// True when `hc_fn_f32` is TP=2 sharded (`[24, 2*H]`, rank 0 owns streams `0..1`, rank 1 owns `2..3`).
    pub fn_tp_sharded: bool,
    pub rows: usize,
    pub hidden: usize,
    pub hc_mult: usize,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub hc_post_alpha: f32,
    pub sinkhorn_iters: usize,
}

pub(crate) fn validate_markov_walk_args(args: &MarkovWalkArgs) -> Result<()> {
    if args.num_reqs > ffi::MARKOV_MAX_REQS {
        return Err(EngineError::Capacity(format!(
            "markov_walk_greedy num_reqs={} exceeds maximum {}",
            args.num_reqs,
            ffi::MARKOV_MAX_REQS
        )));
    }
    if args.markov_rank == 0 || args.vocab_size == 0 || args.local_vocab == 0 {
        return Err(EngineError::Config {
            field: "MarkovWalkArgs".to_owned(),
            reason: format!(
                "markov_rank ({}), vocab_size ({}), and local_vocab ({}) must be > 0",
                args.markov_rank, args.vocab_size, args.local_vocab
            ),
        });
    }
    if args.base_logits_bf16.is_null()
        || args.markov_embed_bf16.is_null()
        || args.markov_head_weights.is_null()
        || args.out_tokens_dev.is_null()
        || args.out_log_q_max_dev.is_null()
    {
        return Err(EngineError::MissingField {
            field: "MarkovWalkArgs required device pointer is NULL".to_owned(),
        });
    }
    if args.step0_bias_bf16.is_null() && args.anchor_tokens_dev.is_null() {
        return Err(EngineError::MissingField {
            field: "anchor_tokens_dev (required when step0_bias_bf16 is NULL)".to_owned(),
        });
    }
    Ok(())
}

pub(crate) fn markov_head_mode(args: &MarkovWalkArgs) -> i32 {
    if args.markov_head_int4 {
        2
    } else if !args.markov_head_scales.is_null() {
        1
    } else {
        0
    }
}
