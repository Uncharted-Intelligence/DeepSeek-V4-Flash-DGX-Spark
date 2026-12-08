// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Deterministic mock backends (`MockExl3Kernels`, `MockAttentionKernels`, `MockComm`,
//! `MockCudaGraphOps`, `MockTokenizer`, `MockLogitsModel`) for testing `dsv4-model` and
//! `dsv4-server` without GPU weights or CUDA hardware.

use crate::arena::ScratchArena;
use crate::cuda_graph::{CudaGraphOps, CudaGraphRunner};
use crate::drafter::{
    fused_markov_step_reduce, sample_categorical, softmax_with_temperature, ConfGateConfig,
    DsparkDrafter, StepRng,
};
use crate::kv_cache::KvCacheManager;
use crate::pipeline::Dsv4Pipeline;
use crate::runtime::{DraftProposal, Dsv4Engine, Dsv4Runtime, LogitsBackend};
use crate::scheduler::{Scheduler, SchedulerConfig};
use crate::tp::{LocalTpChannel, TpControlChannel};
use crate::weights::ModelWeights;
use crate::GenerateRequest;
use dsv4_attn::{
    AttentionKernels, CompressedStepContext, IndexerStepParams, SparseMlaParams,
    StepAttnMetadata, V4CompressorStepParams,
};
use dsv4_comm::{
    AllReduceMhcArgs, AllReduceMhcPiggybackArgs, AllReduceMhcPrefillArgs, CommBackend,
    MarkovWalkArgs,
};
use dsv4_core::{
    Codebook, DType, DevicePtr, EngineConfig, EngineError, MetricsRegistry, ModelConfig, Result,
};
use dsv4_cuda::{CudaEvent, CudaGraphExec, CudaStream};
use dsv4_exl3::{Exl3Kernels, MoeBankView};
use dsv4_loader::ChatTokenizer;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Compact V4 Flash-compatible `ModelConfig` preserving exact V4 Flash schedules (or full 43-layer config).
pub fn sample_v4_flash_model_config(num_hidden_layers: usize) -> ModelConfig {
    let mut compress_ratios = Vec::with_capacity(num_hidden_layers + 3);
    for l in 0..num_hidden_layers {
        let cr = if l < 2 {
            0
        } else if l % 2 == 0 {
            4
        } else {
            128
        };
        compress_ratios.push(cr);
    }
    compress_ratios.extend([0, 0, 0]);

    let kv_source_layer_ids: Vec<usize> = (2..num_hidden_layers).collect();
    let index_source_layer_ids: Vec<usize> = (2..num_hidden_layers)
        .filter(|&l| compress_ratios[l] == 4)
        .collect();

    ModelConfig {
        model_type: Some("deepseek_v4".to_owned()),
        vocab_size: 128,
        hidden_size: 5120,
        num_hidden_layers,
        moe_intermediate_size: 2304,
        num_attention_heads: 64,
        num_key_value_heads: 1,
        head_dim: 512,
        qk_rope_head_dim: 64,
        q_lora_rank: 1280,
        o_lora_rank: 1024,
        o_groups: 8,
        sliding_window: 128,
        max_position_embeddings: 1_048_576,
        rope_theta: 10_000.0,
        compress_rope_theta: 160_000.0,
        compress_ratios,
        kv_source_layer_ids,
        index_source_layer_ids,
        candidate_topk_blocks: 2048,
        candidate_block_size: 8,
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 512,
        n_routed_experts: 384,
        num_experts_per_tok: 6,
        n_shared_experts: 1,
        routed_scaling_factor: 1.5,
        swiglu_limit: 10.0,
        rms_norm_eps: 1e-20,
        hc_mult: 4,
        hc_post_alpha: 2.0,
        hc_sinkhorn_iters: 20,
        hc_eps: 1e-6,
        num_hash_layers: 0,
        dspark_n_routed_experts: 128,
        dspark_num_experts_per_tok: 4,
        num_nextn_predict_layers: 3,
        image_token_id: 129_264,
        quantization_config: None,
    }
}

#[derive(Debug, Default)]
pub struct MockExl3Kernels {
    pub calls: Mutex<Vec<String>>,
    pub wide_down_tile_calls: AtomicU64,
    pub union_top5_calls: AtomicU64,
    pub wfmt_dense_calls: AtomicU64,
    pub fp8_batched_calls: AtomicU64,
    pub wfmt_batched_calls: AtomicU64,
    pub rms_norm_calls: AtomicU64,
    pub mhc_post_update_calls: AtomicU64,
    pub mxfp8_bmm_calls: AtomicU64,
    pub bf16_add_inplace_calls: AtomicU64,
    pub mhc_stream_mean_pack_calls: AtomicU64,
    pub bf16_add_row_reduce_lse_calls: AtomicU64,
    pub fused_prefill_mhc_calls: AtomicU64,
    pub mhc_tp2_part_calls: AtomicU64,
    pub mhc_sinkhorn_finalize_calls: AtomicU64,
    pub fused_prefill_mhc_tp2_part_calls: AtomicU64,
    pub router_topks: Mutex<Vec<usize>>,
    pub moe_padding_masks: Mutex<Vec<DevicePtr>>,
}

impl MockExl3Kernels {
    fn record_call(&self, call: String) {
        self.calls.lock().unwrap().push(call);
    }

    fn record_moe_pipe(&self, wide_down_tile: bool, union_flag: bool, padding_mask: DevicePtr) {
        if wide_down_tile {
            self.wide_down_tile_calls.fetch_add(1, Ordering::Relaxed);
        }
        if union_flag {
            self.union_top5_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.moe_padding_masks.lock().unwrap().push(padding_mask);
    }

    fn check_non_null(op: &str, ptrs: &[DevicePtr]) -> Result<()> {
        if ptrs.iter().any(|p| p.is_null()) {
            return Err(EngineError::Cuda {
                op: op.to_owned(),
                code: -1,
                message: "null device pointer".to_owned(),
            });
        }
        Ok(())
    }
}

impl Exl3Kernels for MockExl3Kernels {
    fn mhc_post_collapse_norm(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        _comb: DevicePtr,
        _post: DevicePtr,
        _pre: DevicePtr,
        _norm_w: DevicePtr,
        _residual_out: DevicePtr,
        _layer_input: DevicePtr,
        rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Result<()> {
        self.record_call(format!(
            "mhc_post_collapse_norm(stream={},rows={rows})",
            stream.0
        ));
        Ok(())
    }

    fn moe_prep_and_grouped_pipe(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
    ) -> Result<()> {
        self.record_moe_pipe(wide_down_tile, false, padding_mask);
        self.record_call(format!(
            "moe_prep_and_grouped_pipe(rows={rows},topk={topk},wide={wide_down_tile})"
        ));
        Ok(())
    }

    fn moe_prep_and_grouped_pipe_ext(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
    ) -> Result<()> {
        self.record_moe_pipe(wide_down_tile, union_top5, padding_mask);
        self.record_call(format!(
            "moe_prep_and_grouped_pipe_ext(rows={rows},topk={topk},wide={wide_down_tile},union_top5={union_top5})"
        ));
        Ok(())
    }

    fn moe_prep_and_grouped_pipe_with_codebook(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        codebook: Codebook,
    ) -> Result<()> {
        self.record_moe_pipe(wide_down_tile, union_top5, padding_mask);
        self.record_call(format!(
            "moe_prep_and_grouped_pipe_with_codebook(rows={rows},topk={topk},wide={wide_down_tile},union_top5={union_top5},cb={codebook:?})"
        ));
        Ok(())
    }

    fn moe_prep_and_grouped_pipe_v4(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        add_in_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
        union_mode: i32,
        codebook: Codebook,
    ) -> Result<()> {
        self.record_moe_pipe(wide_down_tile, union_mode != 0, padding_mask);
        self.record_call(format!(
            "moe_prep_and_grouped_pipe_v4(rows={rows},topk={topk},wide={wide_down_tile},union_mode={union_mode},add_in={},cb={codebook:?})",
            !add_in_bf16.is_null()
        ));
        Ok(())
    }

    fn moe_prep_and_grouped_pipe_v4_staged(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        add_in_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
        union_mode: i32,
        decode_stage: i32,
        codebook: Codebook,
    ) -> Result<()> {
        if decode_stage != 1 {
            self.record_moe_pipe(wide_down_tile, union_mode != 0, padding_mask);
        }
        self.record_call(format!(
            "moe_prep_and_grouped_pipe_v4_staged(rows={rows},topk={topk},wide={wide_down_tile},union_mode={union_mode},stage={decode_stage},add_in={},cb={codebook:?})",
            !add_in_bf16.is_null()
        ));
        Ok(())
    }

    fn moe_decode_stage(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _expert_ids: DevicePtr,
        _expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        _bank: &MoeBankView,
        _out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        _swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        codebook: Codebook,
        decode_stage: i32,
    ) -> Result<()> {
        if decode_stage != 1 {
            self.record_moe_pipe(wide_down_tile, union_top5, padding_mask);
        }
        self.record_call(format!(
            "moe_decode_stage(rows={rows},topk={topk},wide={wide_down_tile},union_top5={union_top5},stage={decode_stage},cb={codebook:?})"
        ));
        Ok(())
    }

    fn router_topk(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_bf16: DevicePtr,
        _bias_f32: DevicePtr,
        _bias_vl_f32: DevicePtr,
        _token_ids: DevicePtr,
        _out_ids: DevicePtr,
        _out_weights: DevicePtr,
        rows: usize,
        _num_experts: usize,
        _hidden: usize,
        topk: usize,
        _routed_scaling_factor: f32,
    ) -> Result<()> {
        self.router_topks.lock().unwrap().push(topk);
        self.calls
            .lock()
            .unwrap()
            .push(format!("router_topk(rows={rows},topk={topk})"));
        Ok(())
    }

    fn bf16_row_gemv(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_bf16: DevicePtr,
        _out_ptr: DevicePtr,
        rows: usize,
        k: usize,
        n: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "bf16_row_gemv(stream={},rows={rows},k={k},n={n},f32={out_f32})",
            stream.0
        ));
        Ok(())
    }

    fn mxfp8_gemv(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_fp8: DevicePtr,
        _w_scale_ue8m0: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mxfp8_gemv(stream={},rows={rows},k={k},n={n})",
            stream.0
        ));
        Ok(())
    }

    fn mxfp8_bmm(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_fp8: DevicePtr,
        _w_scale_ue8m0: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        groups: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        self.mxfp8_bmm_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "mxfp8_bmm(stream={},rows={rows},groups={groups},k={k},n={n})",
            stream.0
        ));
        Ok(())
    }

    fn embed_lookup_i64(
        &self,
        stream: CudaStream,
        _token_ids_i64: DevicePtr,
        _table_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "embed_lookup_i64(stream={},rows={rows},vocab={vocab_size},h={hidden})",
            stream.0
        ));
        Ok(())
    }

    fn rms_norm(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        _eps: f32,
    ) -> Result<()> {
        self.rms_norm_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "rms_norm(stream={},rows={rows},h={hidden})",
            stream.0
        ));
        Ok(())
    }

    fn rms_norm_split_pair(
        &self,
        stream: CudaStream,
        _packed_bf16: DevicePtr,
        packed_stride: usize,
        _w0_bf16: DevicePtr,
        _out0_bf16: DevicePtr,
        d0: usize,
        _w1_bf16: DevicePtr,
        _out1_bf16: DevicePtr,
        d1: usize,
        rows: usize,
        _eps: f32,
    ) -> Result<()> {
        self.rms_norm_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "rms_norm_split_pair(stream={},rows={rows},stride={packed_stride},d0={d0},d1={d1})",
            stream.0
        ));
        Ok(())
    }

    fn rms_norm_split_pair_tail(
        &self,
        stream: CudaStream,
        _packed_bf16: DevicePtr,
        packed_stride: usize,
        _w0_bf16: DevicePtr,
        _out0_bf16: DevicePtr,
        d0: usize,
        _w1_bf16: DevicePtr,
        _out1_bf16: DevicePtr,
        d1: usize,
        _out2_bf16: DevicePtr,
        d2: usize,
        rows: usize,
        _eps: f32,
    ) -> Result<()> {
        self.rms_norm_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "rms_norm_split_pair_tail(stream={},rows={rows},stride={packed_stride},d0={d0},d1={d1},d2={d2})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_compute_mixes(
        &self,
        stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_fn_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_compute_mixes(stream={},rows={rows},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_compute_mixes_bf16(
        &self,
        stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_fn_bf16: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_compute_mixes(stream={},rows={rows},hc={hc_mult},bf16=true)",
            stream.0
        ));
        Ok(())
    }

    fn mhc_compute_mixes_bf16_stage(
        &self,
        stream: CudaStream,
        stage: i32,
        _residual_bf16: DevicePtr,
        _hc_fn_bf16: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_compute_mixes_stage(stream={},stage={stage},rows={rows},hc={hc_mult},bf16=true)",
            stream.0
        ));
        Ok(())
    }

    fn mhc_compute_mixes_fp8_stage(
        &self,
        stream: CudaStream,
        stage: i32,
        _residual_bf16: DevicePtr,
        _hc_fn_fp8: DevicePtr,
        _hc_fn_scale_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_compute_mixes_fp8_stage(stream={},stage={stage},rows={rows},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }

    fn wfmt_dense_linear(
        &self,
        _stream: CudaStream,
        fmt: i32,
        _weight_ptr: DevicePtr,
        _shift_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.wfmt_dense_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "wfmt_dense_linear(fmt={fmt},m={m},n={n},k={k})"
        ));
        Ok(())
    }

    fn fp8_block128_batched_linear(
        &self,
        _stream: CudaStream,
        _wgemm_fp8_ptr: DevicePtr,
        _raw_fp8_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.fp8_batched_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "fp8_block128_batched_linear(m={m},groups={groups},n={n_per_group},k={k})"
        ));
        Ok(())
    }

    fn wfmt_batched_linear_fmt(
        &self,
        _stream: CudaStream,
        fmt: i32,
        _wgemm_codes_ptr: DevicePtr,
        _wgemm_shifts_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.wfmt_batched_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "wfmt_batched_linear_fmt(fmt={fmt},m={m},groups={groups},n={n_per_group},k={k})"
        ));
        Ok(())
    }

    fn wfmt_batched_linear(
        &self,
        _stream: CudaStream,
        _wgemm_codes_ptr: DevicePtr,
        _wgemm_shifts_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.wfmt_batched_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "wfmt_batched_linear(m={m},groups={groups},n={n_per_group},k={k})"
        ));
        Ok(())
    }

    fn router_hash_gather(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _gate_w_bf16: DevicePtr,
        _input_ids_i64: DevicePtr,
        _tid2eid_i32: DevicePtr,
        rows: usize,
        hidden: usize,
        vocab_size: usize,
        num_experts: usize,
        top_k: usize,
        _routed_scaling_factor: f32,
        _out_ids_i32: DevicePtr,
        _out_weights_f32: DevicePtr,
    ) -> Result<()> {
        self.router_topks.lock().unwrap().push(top_k);
        self.calls.lock().unwrap().push(format!(
            "router_hash_gather(rows={rows},h={hidden},vocab={vocab_size},E={num_experts},topk={top_k})"
        ));
        Ok(())
    }

    fn swiglu_clamp(
        &self,
        stream: CudaStream,
        _gate_up_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        inter: usize,
        _limit: f32,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "swiglu_clamp(stream={},rows={rows},inter={inter})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_broadcast_input(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        _hidden: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_broadcast_input(stream={},rows={rows},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_post_update(
        &self,
        stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        _comb_f32: DevicePtr,
        _post_f32: DevicePtr,
        _residual_out_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        _hidden: usize,
    ) -> Result<()> {
        self.mhc_post_update_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "mhc_post_update(stream={},rows={rows},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_head_collapse(
        &self,
        stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_head_fn_f32: DevicePtr,
        _hc_head_scale_f32: DevicePtr,
        _hc_head_base_f32: DevicePtr,
        _out_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_head_collapse(stream={},rows={rows},h={hidden},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_post_collapse_norm_and_mixes(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb: DevicePtr,
        post: DevicePtr,
        pre: DevicePtr,
        norm_w: DevicePtr,
        residual_out: DevicePtr,
        layer_input: DevicePtr,
        hc_fn_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.fused_prefill_mhc_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "mhc_post_collapse_norm_and_mixes(stream={},rows={rows},null_res_out={})",
            stream.0,
            residual_out.is_null()
        ));
        self.mhc_post_collapse_norm(
            stream,
            x_bf16,
            residual_bf16,
            comb,
            post,
            pre,
            norm_w,
            residual_out,
            layer_input,
            rows,
            hidden,
            rms_eps,
        )?;
        let mix_res = if residual_out.is_null() {
            residual_bf16
        } else {
            residual_out
        };
        self.mhc_compute_mixes(
            stream,
            mix_res,
            hc_fn_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_compute_mixes_tp2_part(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        hc_fn_local_f32: DevicePtr,
        out_part_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        hc_mult: usize,
        tp_rank: usize,
    ) -> Result<()> {
        Self::check_non_null(
            "MockExl3Kernels::mhc_compute_mixes_tp2_part",
            &[residual_bf16, hc_fn_local_f32, out_part_f32],
        )?;
        self.mhc_tp2_part_calls.fetch_add(1, Ordering::Relaxed);
        self.record_call(format!(
            "mhc_compute_mixes_tp2_part(stream={},rows={rows},hc={hc_mult},rank={tp_rank})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_sinkhorn_finalize_hc4(
        &self,
        stream: CudaStream,
        reduced_part_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        _hidden: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Self::check_non_null(
            "MockExl3Kernels::mhc_sinkhorn_finalize_hc4",
            &[
                reduced_part_f32,
                hc_scale_f32,
                hc_base_f32,
                out_pre_f32,
                out_post_f32,
                out_comb_f32,
            ],
        )?;
        self.mhc_sinkhorn_finalize_calls
            .fetch_add(1, Ordering::Relaxed);
        self.record_call(format!(
            "mhc_sinkhorn_finalize_hc4(stream={},rows={rows})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_post_collapse_norm_and_mixes_tp2_part(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb: DevicePtr,
        post: DevicePtr,
        pre: DevicePtr,
        norm_w: DevicePtr,
        residual_out: DevicePtr,
        layer_input: DevicePtr,
        hc_fn_local_f32: DevicePtr,
        out_part_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        tp_rank: usize,
        rms_eps: f32,
    ) -> Result<()> {
        self.fused_prefill_mhc_tp2_part_calls
            .fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "mhc_post_collapse_norm_and_mixes_tp2_part(stream={},rows={rows},null_res_out={},rank={tp_rank})",
            stream.0,
            residual_out.is_null()
        ));
        self.mhc_post_collapse_norm(
            stream,
            x_bf16,
            residual_bf16,
            comb,
            post,
            pre,
            norm_w,
            residual_out,
            layer_input,
            rows,
            hidden,
            rms_eps,
        )?;
        let mix_res = if residual_out.is_null() {
            residual_bf16
        } else {
            residual_out
        };
        self.mhc_compute_mixes_tp2_part(
            stream,
            mix_res,
            hc_fn_local_f32,
            out_part_f32,
            rows,
            hidden,
            hc_mult,
            tp_rank,
        )
    }

    fn bf16_add_inplace(
        &self,
        stream: CudaStream,
        _dst_bf16: DevicePtr,
        _src_bf16: DevicePtr,
        num_elems: usize,
    ) -> Result<()> {
        self.bf16_add_inplace_calls.fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "bf16_add_inplace(stream={},n={num_elems})",
            stream.0
        ));
        Ok(())
    }

    fn mhc_stream_mean_pack(
        &self,
        stream: CudaStream,
        _res_bf16: DevicePtr,
        _dst_concat_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
        tap_idx: usize,
        num_taps: usize,
    ) -> Result<()> {
        self.mhc_stream_mean_pack_calls
            .fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "mhc_stream_mean_pack(stream={},rows={rows},hc={hc_mult},h={hidden},tap={tap_idx}/{num_taps})",
            stream.0
        ));
        Ok(())
    }

    fn bf16_add_row_reduce_lse(
        &self,
        stream: CudaStream,
        _base_bf16: DevicePtr,
        bias_bf16: DevicePtr,
        _out_argmax_i32: DevicePtr,
        _out_max_f32: DevicePtr,
        _out_lse_f32: DevicePtr,
        rows: usize,
        cols: usize,
        vocab_offset: usize,
    ) -> Result<()> {
        self.bf16_add_row_reduce_lse_calls
            .fetch_add(1, Ordering::Relaxed);
        self.calls.lock().unwrap().push(format!(
            "bf16_add_row_reduce_lse(stream={},rows={rows},cols={cols},off={vocab_offset},bias={})",
            stream.0,
            !bias_bf16.is_null()
        ));
        Ok(())
    }

    fn mhc_collapse_norm(
        &self,
        stream: CudaStream,
        _residual_bf16: DevicePtr,
        _pre_f32: DevicePtr,
        _norm_w_bf16: DevicePtr,
        _layer_input_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        _eps: f32,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "mhc_collapse_norm(stream={},rows={rows},h={hidden},hc={hc_mult})",
            stream.0
        ));
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct MockAttentionKernels {
    pub calls: Mutex<Vec<String>>,
    pub fused_mla_inv_rope_calls: AtomicU64,
}

impl AttentionKernels for MockAttentionKernels {
    fn build_batched_swa_metadata(&self, _stream: CudaStream, meta: &StepAttnMetadata) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "build_batched_swa_metadata(tokens={},reqs={},causal={})",
            meta.num_tokens, meta.num_reqs, meta.is_causal
        ));
        Ok(())
    }

    fn rope_and_quant_swa_kv(
        &self,
        _stream: CudaStream,
        _q: DevicePtr,
        _kv: DevicePtr,
        _positions: DevicePtr,
        _kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "rope_and_quant_swa_kv(tokens={},cr={compress_ratio})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn rope_and_quant_swa_kv_with_q_norm(
        &self,
        _stream: CudaStream,
        _q: DevicePtr,
        _kv: DevicePtr,
        _positions: DevicePtr,
        _kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
        apply_q_norm: bool,
        _q_norm_eps: f32,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "rope_and_quant_swa_kv_with_q_norm(tokens={},cr={compress_ratio},q_norm={apply_q_norm})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn compress_kv_step(
        &self,
        _stream: CudaStream,
        _kv_latent: DevicePtr,
        _gate_logits: DevicePtr,
        _compressed_kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "compress_kv_step(tokens={},cr={compress_ratio})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn compress_kv_step_strided(
        &self,
        _stream: CudaStream,
        _kv_latent: DevicePtr,
        _gate_logits: DevicePtr,
        _compressed_kv_cache: DevicePtr,
        meta: &StepAttnMetadata,
        compress_ratio: usize,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "compress_kv_step_strided(tokens={},cr={compress_ratio},kv_stride={kv_row_stride},gate_stride={gate_row_stride})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn compress_kv_step_v4(&self, _stream: CudaStream, p: &V4CompressorStepParams) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "compress_kv_step_v4(tokens={},cr={},dim={})",
            p.num_tokens, p.compress_ratio, p.head_dim
        ));
        Ok(())
    }

    fn compress_kv_step_v4_strided(
        &self,
        _stream: CudaStream,
        p: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "compress_kv_step_v4_strided(tokens={},cr={},dim={},kv_stride={kv_row_stride},gate_stride={gate_row_stride})",
            p.num_tokens, p.compress_ratio, p.head_dim
        ));
        Ok(())
    }

    fn compress_kv_idx_cr128_fused(
        &self,
        _stream: CudaStream,
        kv: &V4CompressorStepParams,
        idx: &V4CompressorStepParams,
        kv_row_stride: usize,
        gate_row_stride: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "compress_kv_idx_cr128_fused(tokens={},kv_dim={},idx_dim={},kv_stride={kv_row_stride},gate_stride={gate_row_stride})",
            kv.num_tokens, kv.head_dim, idx.head_dim
        ));
        Ok(())
    }

    fn sparse_indexer_topk(
        &self,
        _stream: CudaStream,
        _index_q_fp8: DevicePtr,
        _index_weights: DevicePtr,
        _index_k_cache: DevicePtr,
        _out_topk_indices: DevicePtr,
        meta: &StepAttnMetadata,
        is_candidate_source: bool,
        topk: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "sparse_indexer_topk(tokens={},cand={is_candidate_source},topk={topk})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn sparse_indexer_topk_full(&self, _stream: CudaStream, p: &IndexerStepParams) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "sparse_indexer_topk_full(tokens={},topk={},cr={})",
            p.num_tokens, p.topk, p.compress_ratio
        ));
        Ok(())
    }

    fn sparse_mla_decode(
        &self,
        _stream: CudaStream,
        _q: DevicePtr,
        _swa_kv_cache: DevicePtr,
        _compressed_kv_cache: DevicePtr,
        _topk_indices: DevicePtr,
        _attn_sink: DevicePtr,
        _out_o: DevicePtr,
        meta: &StepAttnMetadata,
        local_heads: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "sparse_mla_decode(tokens={},heads={local_heads})",
            meta.num_tokens
        ));
        Ok(())
    }

    fn sparse_mla_forward(&self, _stream: CudaStream, p: &SparseMlaParams) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "sparse_mla_forward(tokens={},heads={})",
            p.num_tokens, p.local_heads
        ));
        Ok(())
    }

    fn sparse_mla_forward_dense_cmp(
        &self,
        _stream: CudaStream,
        p: &SparseMlaParams,
        _cmp_dense_lens: DevicePtr,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "sparse_mla_forward_dense_cmp(tokens={},heads={})",
            p.num_tokens, p.local_heads
        ));
        Ok(())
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
        self.fused_mla_inv_rope_calls
            .fetch_add(1, Ordering::Relaxed);
        self.sparse_mla_forward_dense_cmp(stream, p, cmp_dense_lens)?;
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
        self.fused_mla_inv_rope_calls
            .fetch_add(1, Ordering::Relaxed);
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

    fn inv_rope(
        &self,
        _stream: CudaStream,
        _o: DevicePtr,
        _positions: DevicePtr,
        _out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "inv_rope(rows={rows},groups={local_groups},hpg={heads_per_group})"
        ));
        Ok(())
    }

    fn inv_rope_with_ratio(
        &self,
        _stream: CudaStream,
        _o: DevicePtr,
        _positions: DevicePtr,
        _out_o_rot: DevicePtr,
        rows: usize,
        local_groups: usize,
        heads_per_group: usize,
        compress_ratio: usize,
        group_major: bool,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "inv_rope_with_ratio(rows={rows},groups={local_groups},hpg={heads_per_group},cr={compress_ratio},gm={group_major})"
        ));
        Ok(())
    }

    fn bind_compressed_context(&self, ctx: CompressedStepContext) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "bind_compressed_context(cr={},max_seq={})",
            ctx.layer_compress_ratio, ctx.indexer_max_seq_len
        ));
        Ok(())
    }

    fn indexer_k_norm_rope_store(
        &self,
        _stream: CudaStream,
        _k_pre: DevicePtr,
        _k_norm_weight: DevicePtr,
        _positions: DevicePtr,
        _k_slot_mapping: DevicePtr,
        _index_k_cache: DevicePtr,
        num_tokens: usize,
        compress_ratio: usize,
        _input_is_bf16: bool,
        _weight_is_bf16: bool,
        _page_tokens: usize,
        _page_stride_bytes: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "indexer_k_norm_rope_store(tokens={num_tokens},cr={compress_ratio})"
        ));
        Ok(())
    }

    fn indexer_q_rope_quant(
        &self,
        _stream: CudaStream,
        _q_raw: DevicePtr,
        _weights_in: DevicePtr,
        _positions: DevicePtr,
        _out_q_fp8: DevicePtr,
        _out_weights: DevicePtr,
        num_tokens: usize,
        compress_ratio: usize,
        _weights_is_bf16: bool,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "indexer_q_rope_quant(tokens={num_tokens},cr={compress_ratio})"
        ));
        Ok(())
    }

    fn indexer_q_rope_quant_strided(
        &self,
        _stream: CudaStream,
        _q_raw: DevicePtr,
        _weights_in: DevicePtr,
        _positions: DevicePtr,
        _out_q_fp8: DevicePtr,
        _out_weights: DevicePtr,
        num_tokens: usize,
        local_heads: usize,
        global_n_heads: usize,
        compress_ratio: usize,
        weights_is_bf16: bool,
        weights_row_stride: usize,
        weights_col_offset: usize,
        weights_round_bf16: bool,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "indexer_q_rope_quant_strided(tokens={num_tokens},local_h={local_heads},global_h={global_n_heads},cr={compress_ratio},bf16={weights_is_bf16},stride={weights_row_stride},off={weights_col_offset},rnd={weights_round_bf16})"
        ));
        Ok(())
    }

    fn indexer_unpack_gathered_q_weights(
        &self,
        _stream: CudaStream,
        _gathered: DevicePtr,
        _out_q_fp8: DevicePtr,
        _out_weights: DevicePtr,
        num_tokens: usize,
        tp_size: usize,
        local_heads: usize,
        shard_stride_bytes: usize,
    ) -> Result<()> {
        self.calls.lock().unwrap().push(format!(
            "indexer_unpack_gathered_q_weights(tokens={num_tokens},tp={tp_size},local_h={local_heads},stride_bytes={shard_stride_bytes})"
        ));
        Ok(())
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
        self.fused_mla_inv_rope_calls
            .fetch_add(1, Ordering::Relaxed);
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
}

#[derive(Debug)]
pub struct MockComm {
    tp_size: usize,
    tp_rank: usize,
    pub enable_markov_walk: bool,
    pub enable_fused_ar_mhc: bool,
    pub enable_fused_ar_mhc_piggyback: bool,
    pub enable_fused_prefill_ar_mhc: bool,
    pub all_reduces: AtomicU64,
    pub all_reduce_history: Mutex<Vec<(usize, DType)>>,
    pub all_gathers: AtomicU64,
    pub all_gather_bytes_total: AtomicU64,
    pub strided_all_gathers: Mutex<Vec<(usize, usize)>>,
    pub greedy_argmaxes: AtomicU64,
    pub markov_walk_calls: AtomicU64,
    pub last_markov_walk_args: Mutex<Option<MarkovWalkArgs>>,
    pub fused_ar_mhc_calls: AtomicU64,
    pub last_fused_ar_mhc_args: Mutex<Option<AllReduceMhcArgs>>,
    pub fused_ar_mhc_piggyback_calls: AtomicU64,
    pub last_fused_ar_mhc_piggyback_args: Mutex<Option<AllReduceMhcPiggybackArgs>>,
    pub fused_prefill_ar_mhc_calls: AtomicU64,
    pub fused_prefill_ar_mhc_history: Mutex<Vec<AllReduceMhcPrefillArgs>>,
}

impl MockComm {
    pub fn new(tp_size: usize, tp_rank: usize) -> Self {
        Self {
            tp_size: tp_size.max(1),
            tp_rank,
            enable_markov_walk: false,
            enable_fused_ar_mhc: false,
            enable_fused_ar_mhc_piggyback: false,
            enable_fused_prefill_ar_mhc: false,
            all_reduces: AtomicU64::new(0),
            all_reduce_history: Mutex::new(Vec::new()),
            all_gathers: AtomicU64::new(0),
            all_gather_bytes_total: AtomicU64::new(0),
            strided_all_gathers: Mutex::new(Vec::new()),
            greedy_argmaxes: AtomicU64::new(0),
            markov_walk_calls: AtomicU64::new(0),
            last_markov_walk_args: Mutex::new(None),
            fused_ar_mhc_calls: AtomicU64::new(0),
            last_fused_ar_mhc_args: Mutex::new(None),
            fused_ar_mhc_piggyback_calls: AtomicU64::new(0),
            last_fused_ar_mhc_piggyback_args: Mutex::new(None),
            fused_prefill_ar_mhc_calls: AtomicU64::new(0),
            fused_prefill_ar_mhc_history: Mutex::new(Vec::new()),
        }
    }

    pub fn with_markov_walk(mut self, enabled: bool) -> Self {
        self.enable_markov_walk = enabled;
        self
    }

    pub fn with_fused_ar_mhc_piggyback(mut self, enabled: bool) -> Self {
        self.enable_fused_ar_mhc_piggyback = enabled;
        self
    }

    pub fn with_fused_ar_mhc(mut self, enabled: bool) -> Self {
        self.enable_fused_ar_mhc = enabled;
        self
    }

    pub fn with_fused_prefill_ar_mhc(mut self, enabled: bool) -> Self {
        self.enable_fused_prefill_ar_mhc = enabled;
        self
    }
}

impl CommBackend for MockComm {
    fn tp_size(&self) -> usize {
        self.tp_size
    }

    fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    fn all_reduce_inplace(
        &self,
        _stream: CudaStream,
        _buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
    ) -> Result<()> {
        self.all_reduces.fetch_add(1, Ordering::Relaxed);
        self.all_reduce_history.lock().unwrap().push((num_elems, dtype));
        Ok(())
    }

    fn all_gather_bytes(
        &self,
        _stream: CudaStream,
        _send_buf: DevicePtr,
        _recv_buf: DevicePtr,
        send_bytes: usize,
    ) -> Result<()> {
        self.all_gathers.fetch_add(1, Ordering::Relaxed);
        self.all_gather_bytes_total
            .fetch_add(send_bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    fn all_gather_strided(
        &self,
        _stream: CudaStream,
        _send_buf: DevicePtr,
        _recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
    ) -> Result<()> {
        self.all_gathers.fetch_add(1, Ordering::Relaxed);
        self.all_gather_bytes_total
            .fetch_add(send_bytes as u64, Ordering::Relaxed);
        self.strided_all_gathers
            .lock()
            .unwrap()
            .push((send_bytes, row_bytes));
        Ok(())
    }

    fn greedy_argmax(
        &self,
        _stream: CudaStream,
        _local_logits: DevicePtr,
        _vocab_offset: usize,
        _local_vocab: usize,
        _rows: usize,
        _out_token_ids: DevicePtr,
    ) -> Result<()> {
        self.greedy_argmaxes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn supports_markov_walk_greedy(&self) -> bool {
        self.enable_markov_walk
    }

    fn markov_walk_greedy(&self, _stream: CudaStream, args: &MarkovWalkArgs) -> Result<()> {
        if !self.enable_markov_walk {
            return Err(EngineError::Unimplemented(
                "MockComm::markov_walk_greedy",
            ));
        }
        self.markov_walk_calls.fetch_add(1, Ordering::Relaxed);
        *self.last_markov_walk_args.lock().unwrap() = Some(*args);
        Ok(())
    }

    fn supports_fused_all_reduce_mhc(&self, rows: usize, hidden: usize, hc_mult: usize) -> bool {
        self.enable_fused_ar_mhc
            && self.tp_size > 1
            && (1..=dsv4_comm::FUSED_MHC_MAX_ROWS).contains(&rows)
            && (hidden == dsv4_comm::FUSED_MHC_HIDDEN || hidden == 4096)
            && hc_mult == dsv4_comm::FUSED_MHC_HC
    }

    fn all_reduce_mhc_post_collapse_norm(
        &self,
        _stream: CudaStream,
        args: &AllReduceMhcArgs,
    ) -> Result<()> {
        if !self.supports_fused_all_reduce_mhc(args.rows, args.hidden, args.hc_mult) {
            return Err(EngineError::Unimplemented(
                "MockComm::all_reduce_mhc_post_collapse_norm",
            ));
        }
        self.fused_ar_mhc_calls.fetch_add(1, Ordering::Relaxed);
        *self.last_fused_ar_mhc_args.lock().unwrap() = Some(*args);
        Ok(())
    }

    fn all_reduce_mhc_post_update(
        &self,
        _stream: CudaStream,
        args: &dsv4_comm::AllReduceMhcPostUpdateArgs,
    ) -> Result<()> {
        if !self.supports_fused_all_reduce_mhc(args.rows, args.hidden, args.hc_mult) {
            return Err(EngineError::Unimplemented(
                "MockComm::all_reduce_mhc_post_update",
            ));
        }
        self.fused_ar_mhc_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn supports_fused_all_reduce_mhc_piggyback(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.enable_fused_ar_mhc_piggyback
            && self.tp_size == 2
            && (1..=dsv4_comm::FUSED_MHC_MAX_ROWS).contains(&rows)
            && hidden == dsv4_comm::FUSED_MHC_HIDDEN
            && hc_mult == dsv4_comm::FUSED_MHC_HC
    }

    fn all_reduce_mhc_piggyback_post_collapse_norm(
        &self,
        _stream: CudaStream,
        args: &AllReduceMhcPiggybackArgs,
    ) -> Result<()> {
        if !self.supports_fused_all_reduce_mhc_piggyback(args.rows, args.hidden, args.hc_mult) {
            return Err(EngineError::Unimplemented(
                "MockComm::all_reduce_mhc_piggyback_post_collapse_norm",
            ));
        }
        self.fused_ar_mhc_piggyback_calls
            .fetch_add(1, Ordering::Relaxed);
        *self.last_fused_ar_mhc_piggyback_args.lock().unwrap() = Some(*args);
        Ok(())
    }

    fn supports_fused_prefill_all_reduce_mhc(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.enable_fused_prefill_ar_mhc
            && self.tp_size > 1
            && rows > 32
            && hidden == 5120
            && hc_mult == 4
    }

    fn all_reduce_mhc_post_collapse_norm_and_mixes_prefill(
        &self,
        _stream: CudaStream,
        args: &AllReduceMhcPrefillArgs,
    ) -> Result<()> {
        self.fused_prefill_ar_mhc_calls
            .fetch_add(1, Ordering::Relaxed);
        self.fused_prefill_ar_mhc_history.lock().unwrap().push(*args);
        Ok(())
    }
}

#[derive(Debug, Default)]
struct CaptureValidationState {
    capturing_main: Option<u64>,
    captured_events: std::collections::HashSet<u64>,
    forked_streams: std::collections::HashSet<u64>,
    event_stream: std::collections::HashMap<u64, u64>,
}

/// Mock CUDA stream/event/graph driver enforcing real CUDA Graph stream-capture legality:
/// - Waiting inside capture on an event recorded outside capture fails with `cudaErrorStreamCaptureInvalidated (901)`.
/// - Ending capture while a forked side stream has not rejoined `main_stream` fails with `cudaErrorStreamCaptureUnjoined (904)`.
#[derive(Debug, Default)]
pub struct MockCudaGraphOps {
    next_id: AtomicU64,
    pub captures: AtomicU64,
    pub launches: AtomicU64,
    pub event_waits: AtomicU64,
    pub copy_2d_calls: AtomicU64,
    pub trace: Mutex<Vec<String>>,
    capture_state: Mutex<CaptureValidationState>,
}

impl CudaGraphOps for MockCudaGraphOps {
    fn main_stream(&self) -> CudaStream {
        CudaStream(1)
    }

    fn side_stream(&self) -> CudaStream {
        CudaStream(2)
    }

    fn begin_capture(&self, stream: CudaStream) -> Result<()> {
        let mut st = self.capture_state.lock().unwrap();
        st.capturing_main = Some(stream.0);
        st.captured_events.clear();
        st.forked_streams.clear();
        st.event_stream.clear();
        self.captures.fetch_add(1, Ordering::Relaxed);
        self.trace.lock().unwrap().push("begin_capture".to_owned());
        Ok(())
    }

    fn end_capture_instantiate(&self, stream: CudaStream) -> Result<CudaGraphExec> {
        let mut st = self.capture_state.lock().unwrap();
        let unjoined = !st.forked_streams.is_empty();
        let unjoined_list: Vec<u64> = st.forked_streams.iter().copied().collect();
        st.capturing_main = None;
        st.captured_events.clear();
        st.forked_streams.clear();
        st.event_stream.clear();
        if unjoined {
            return Err(EngineError::Cuda {
                op: format!("end_capture_instantiate(stream={})", stream.0),
                code: 904,
                message: format!(
                    "cudaErrorStreamCaptureUnjoined: forked streams {:?} not joined onto main stream",
                    unjoined_list
                ),
            });
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        self.trace.lock().unwrap().push("end_capture".to_owned());
        Ok(CudaGraphExec(id))
    }

    fn launch_graph(&self, _exec: CudaGraphExec, _stream: CudaStream) -> Result<()> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        self.trace.lock().unwrap().push("launch_graph".to_owned());
        Ok(())
    }

    fn destroy_graph(&self, _exec: CudaGraphExec) -> Result<()> {
        Ok(())
    }

    fn create_event(&self) -> Result<CudaEvent> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(CudaEvent(id))
    }

    fn record_event(&self, event: CudaEvent, stream: CudaStream) -> Result<()> {
        let mut st = self.capture_state.lock().unwrap();
        if let Some(main_id) = st.capturing_main {
            if stream.0 == main_id || st.forked_streams.contains(&stream.0) {
                st.captured_events.insert(event.0);
                st.event_stream.insert(event.0, stream.0);
            }
        }
        Ok(())
    }

    fn stream_wait_event(&self, stream: CudaStream, event: CudaEvent) -> Result<()> {
        self.event_waits.fetch_add(1, Ordering::Relaxed);
        let mut st = self.capture_state.lock().unwrap();
        if st.capturing_main.is_none() {
            self.trace
                .lock()
                .unwrap()
                .push(format!("wait_ext(s={},ev={})", stream.0, event.0));
        }
        if let Some(main_id) = st.capturing_main {
            if !st.captured_events.contains(&event.0) {
                return Err(EngineError::Cuda {
                    op: format!("stream_wait_event(stream={}, event={})", stream.0, event.0),
                    code: 901,
                    message: "cudaErrorStreamCaptureInvalidated: waiting on external event recorded outside capture".to_owned(),
                });
            }
            if stream.0 != main_id {
                st.forked_streams.insert(stream.0);
            } else if let Some(&src_stream) = st.event_stream.get(&event.0) {
                if src_stream != main_id {
                    st.forked_streams.remove(&src_stream);
                }
            }
        }
        Ok(())
    }

    fn synchronize_stream(&self, _stream: CudaStream) -> Result<()> {
        Ok(())
    }

    fn copy_d2d_2d(
        &self,
        _stream: CudaStream,
        _dst: DevicePtr,
        _dst_pitch: usize,
        _src: DevicePtr,
        _src_pitch: usize,
        _width_bytes: usize,
        _height: usize,
    ) -> Result<()> {
        self.copy_2d_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Deterministic mock tokenizer supporting thinking vs non-thinking templates, `<think>`/`</think>`,
/// and exact byte-level round-trip for ASCII tokens.
pub struct MockTokenizer {
    vocab: Vec<String>,
    pub eos_id: u32,
    pub think_open_id: u32,
    pub think_close_id: u32,
    pub think_mode_marker_id: u32,
    pub nonthink_mode_marker_id: u32,
}

impl MockTokenizer {
    pub fn new() -> Self {
        let mut vocab = Vec::with_capacity(128);
        vocab.push("<bos>".to_owned()); // 0
        vocab.push("<eos>".to_owned()); // 1
        vocab.push("<think>".to_owned()); // 2
        vocab.push("</think>".to_owned()); // 3
        vocab.push("<mode:think>".to_owned()); // 4
        vocab.push("<mode:nothink>".to_owned()); // 5
        vocab.push("391".to_owned()); // 6
        vocab.push("hello".to_owned()); // 7
        vocab.push(" world".to_owned()); // 8
        vocab.push(" reasoning".to_owned()); // 9
        vocab.push(" step".to_owned()); // 10
        vocab.push("!".to_owned()); // 11
        while vocab.len() < 128 {
            let idx = vocab.len();
            vocab.push(format!(" tok{idx}"));
        }
        Self {
            vocab,
            eos_id: 1,
            think_open_id: 2,
            think_close_id: 3,
            think_mode_marker_id: 4,
            nonthink_mode_marker_id: 5,
        }
    }

    pub fn token_id_for(&self, piece: &str) -> Option<u32> {
        self.vocab.iter().position(|t| t == piece).map(|i| i as u32)
    }

    /// Raw text encoding without chat template wrappers (optional BOS when `add_special_tokens == true`).
    pub fn encode_raw_text(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() + usize::from(add_special_tokens));
        if add_special_tokens {
            ids.push(0u32); // BOS
        }
        self.push_byte_tokens(text, &mut ids);
        ids
    }

    fn push_byte_tokens(&self, text: &str, out: &mut Vec<u32>) {
        let span = self.vocab.len() as u32 - 12;
        for byte in text.as_bytes() {
            out.push(12 + (u32::from(*byte) % span));
        }
    }
}

impl Default for MockTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatTokenizer for MockTokenizer {
    fn encode_chat(
        &self,
        messages_json: &[serde_json::Value],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        let mut ids = vec![0u32]; // BOS
        for msg in messages_json {
            let content = msg
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            self.push_byte_tokens(content, &mut ids);
        }
        if add_generation_prompt {
            ids.push(if enable_thinking {
                self.think_mode_marker_id
            } else {
                self.nonthink_mode_marker_id
            });
        }
        Ok(ids)
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in tokens {
            if id == self.eos_id {
                continue;
            }
            if let Some(s) = self.vocab.get(id as usize) {
                out.push_str(s);
            } else {
                out.push_str(&format!("<unk:{id}>"));
            }
        }
        Ok(out)
    }

    fn encode_raw(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        Ok(self.encode_raw_text(text, add_special_tokens))
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }
}

/// Deterministic mock logits producer for both target and DSpark drafter.
pub struct MockLogitsModel {
    pub vocab_size: usize,
    /// Fixed output sequence emitted by target model (cycles or terminates on EOS).
    pub scripted_target_tokens: Vec<u32>,
    /// Optional divergence index where drafter proposes a wrong token (to test rejection sampling).
    pub draft_mismatch_step: Option<usize>,
    /// Peak logit margin controlling confidence (`high` -> confgate picks cap 5, `low` -> smaller cap).
    pub draft_peak_logit: f32,
}

impl MockLogitsModel {
    pub fn new(vocab_size: usize, scripted_target_tokens: Vec<u32>) -> Self {
        Self {
            vocab_size,
            scripted_target_tokens,
            draft_mismatch_step: None,
            draft_peak_logit: 10.0,
        }
    }

    fn logits_peaked_at(&self, winner: u32, peak: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; self.vocab_size];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = -0.01 * (i as f32);
        }
        if (winner as usize) < self.vocab_size {
            v[winner as usize] = peak;
        }
        v
    }

    fn prompt_base(seq_tokens: &[u32]) -> usize {
        seq_tokens
            .iter()
            .position(|&t| t == 4 || t == 5)
            .map(|p| p + 1)
            .unwrap_or(seq_tokens.len())
    }

    fn next_target_token(&self, prefix_len: usize, prompt_base: usize) -> u32 {
        let gen_idx = prefix_len.saturating_sub(prompt_base);
        self.scripted_target_tokens
            .get(gen_idx)
            .copied()
            .unwrap_or(1) // EOS
    }
}

impl LogitsBackend for MockLogitsModel {
    fn eval_target_rows(
        &self,
        seq_tokens: &[u32],
        start_pos: usize,
        row_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let prompt_base = Self::prompt_base(seq_tokens);
        let mut rows = Vec::with_capacity(row_tokens.len());
        for i in 0..row_tokens.len() {
            let pos = start_pos + i + 1;
            let winner = self.next_target_token(pos, prompt_base);
            rows.push(self.logits_peaked_at(winner, 8.0));
        }
        Ok(rows)
    }

    fn eval_draft_proposal(
        &self,
        seq_tokens: &[u32],
        _anchor_token: u32,
        num_spec_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
    ) -> Result<DraftProposal> {
        let prompt_base = Self::prompt_base(seq_tokens);
        let mut draft_tokens = Vec::with_capacity(num_spec_tokens);
        let mut draft_logits = Vec::with_capacity(num_spec_tokens);
        let mut log_q_max = Vec::with_capacity(num_spec_tokens);

        for step in 0..num_spec_tokens {
            let mut winner = self.next_target_token(seq_tokens.len() + step, prompt_base);
            if self.draft_mismatch_step == Some(step) {
                winner = ((winner as usize + 1) % self.vocab_size) as u32;
            }
            let logits = self.logits_peaked_at(winner, self.draft_peak_logit);
            let red = fused_markov_step_reduce(&logits)?;
            let tok = if temperature <= 0.0 {
                red.argmax_id
            } else {
                let probs = softmax_with_temperature(&logits, temperature)?;
                let mut rng = StepRng::new(seed.unwrap_or(0), seq_tokens.len() + step, 0xD2AF7);
                sample_categorical(&probs, rng.next_f64())
            };
            draft_tokens.push(tok);
            draft_logits.push(logits);
            log_q_max.push(red.log_q_max);
        }

        Ok(DraftProposal {
            draft_tokens,
            draft_logits,
            log_q_max,
        })
    }
}

/// Convenience builder for spinning up a complete mock `Dsv4Runtime` in unit & HTTP integration tests.
pub fn build_mock_runtime(
    scripted_target_tokens: Vec<u32>,
    num_layers: usize,
    enable_drafter: bool,
) -> Result<(Arc<Dsv4Runtime>, Arc<MetricsRegistry>)> {
    let model_cfg = sample_v4_flash_model_config(num_layers);
    let engine_cfg = EngineConfig {
        model_dir: std::path::PathBuf::from("mock-model"),
        served_model_id: "deepseek-v4-flash".to_owned(),
        tp_size: 1,
        tp_rank: 0,
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 512 * 1024 * 1024,
        enable_depthgate: true,
        ..EngineConfig::default()
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model_cfg, 1)?);
    let sched_cfg =
        SchedulerConfig::from_engine_config(&engine_cfg, if enable_drafter { 5 } else { 0 });
    let arena = ScratchArena::plan(
        &model_cfg,
        &engine_cfg,
        sched_cfg.prefill_chunk_size,
        5,
        DevicePtr(0x2000_0000),
    )?;
    let exl3: Arc<dyn Exl3Kernels> = Arc::new(MockExl3Kernels::default());
    let attn: Arc<dyn AttentionKernels> = Arc::new(MockAttentionKernels::default());
    let comm: Arc<dyn CommBackend> = Arc::new(MockComm::new(1, 0));
    let graph_ops = Arc::new(MockCudaGraphOps::default());
    let graph_runner = CudaGraphRunner::new(graph_ops, &engine_cfg, true);

    let drafter = if enable_drafter {
        let confgate = ConfGateConfig::default_v4_flash(engine_cfg.enable_depthgate, 5)?;
        Some(DsparkDrafter::new(
            model_cfg.clone(),
            engine_cfg.clone(),
            confgate,
            Arc::clone(&weights),
            arena.clone(),
            Arc::clone(&exl3),
            Arc::clone(&attn),
            Arc::clone(&comm),
            &graph_runner,
        )?)
    } else {
        None
    };

    let pipeline = Dsv4Pipeline::new(
        model_cfg.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        exl3,
        attn,
        comm,
        graph_runner,
    )?;

    let kv_cache = KvCacheManager::from_configs(&model_cfg, &engine_cfg)?;
    let scheduler = Scheduler::new(sched_cfg, kv_cache, Arc::clone(&metrics));
    let tokenizer: Arc<dyn ChatTokenizer> = Arc::new(MockTokenizer::new());
    let logits: Arc<dyn LogitsBackend> =
        Arc::new(MockLogitsModel::new(model_cfg.vocab_size, scripted_target_tokens));
    let tp_channel: Arc<dyn TpControlChannel> = Arc::new(LocalTpChannel);

    // Leave `raw_encoder` unset so `Dsv4Runtime::encode_raw` exercises `ChatTokenizer::encode_raw`.
    let engine = Dsv4Engine::new(
        pipeline,
        drafter,
        scheduler,
        tp_channel,
        tokenizer,
        logits,
        Arc::clone(&metrics),
    );
    let runtime = Arc::new(Dsv4Runtime::start(engine, 64));
    Ok((runtime, metrics))
}

/// Default mock `EngineConfig` for unit and integration tests.
pub fn mock_engine_config(tp_size: usize, tp_rank: usize) -> EngineConfig {
    EngineConfig {
        model_dir: std::path::PathBuf::from("mock-model"),
        tp_size,
        tp_rank,
        ..EngineConfig::default()
    }
}

/// Convenience builder for `GenerateRequest` in unit and integration tests.
pub fn mock_generate_request(
    request_id: impl Into<String>,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
) -> GenerateRequest {
    GenerateRequest {
        request_id: request_id.into(),
        prompt_tokens,
        max_tokens,
        ..GenerateRequest::default()
    }
}

/// Bundled mock kernel, communication, and CUDA graph backends for pipeline/drafter tests.
pub struct MockBackends {
    pub exl3: Arc<MockExl3Kernels>,
    pub attn: Arc<MockAttentionKernels>,
    pub comm: Arc<MockComm>,
    pub graph_ops: Arc<MockCudaGraphOps>,
}

impl MockBackends {
    pub fn new(tp_size: usize, tp_rank: usize) -> Self {
        Self {
            exl3: Arc::new(MockExl3Kernels::default()),
            attn: Arc::new(MockAttentionKernels::default()),
            comm: Arc::new(MockComm::new(tp_size, tp_rank)),
            graph_ops: Arc::new(MockCudaGraphOps::default()),
        }
    }
}

/// Builds a `Dsv4Pipeline` with fresh `MockBackends` from an existing `ModelWeights` and `ScratchArena`.
pub fn build_mock_pipeline(
    model: &ModelConfig,
    engine_cfg: &EngineConfig,
    weights: Arc<ModelWeights>,
    arena: ScratchArena,
    capture_enabled: bool,
) -> Result<(Dsv4Pipeline, MockBackends)> {
    let backends = MockBackends::new(engine_cfg.tp_size, engine_cfg.tp_rank);
    let runner = CudaGraphRunner::new(
        Arc::clone(&backends.graph_ops) as _,
        engine_cfg,
        capture_enabled,
    );
    let pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        Arc::clone(&backends.exl3) as _,
        Arc::clone(&backends.attn) as _,
        Arc::clone(&backends.comm) as _,
        runner,
    )?;
    Ok((pipe, backends))
}

/// Builds a `DsparkDrafter` sharing `MockBackends` with an existing pipeline/arena.
pub fn build_mock_drafter(
    model: &ModelConfig,
    engine_cfg: &EngineConfig,
    confgate: ConfGateConfig,
    weights: Arc<ModelWeights>,
    arena: ScratchArena,
    backends: &MockBackends,
    capture_enabled: bool,
) -> Result<DsparkDrafter> {
    let runner = CudaGraphRunner::new(
        Arc::clone(&backends.graph_ops) as _,
        engine_cfg,
        capture_enabled,
    );
    DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        confgate,
        weights,
        arena,
        Arc::clone(&backends.exl3) as _,
        Arc::clone(&backends.attn) as _,
        Arc::clone(&backends.comm) as _,
        &runner,
    )
}

/// Builds a `Scheduler` and `MetricsRegistry` from `ModelConfig` and `EngineConfig`.
pub fn build_mock_scheduler(
    model: &ModelConfig,
    engine_cfg: &EngineConfig,
    num_spec_tokens: usize,
) -> Result<(Scheduler, Arc<MetricsRegistry>)> {
    let kv_cache = KvCacheManager::from_configs(model, engine_cfg)?;
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig::from_engine_config(engine_cfg, num_spec_tokens);
    Ok((Scheduler::new(sched_cfg, kv_cache, Arc::clone(&metrics)), metrics))
}
