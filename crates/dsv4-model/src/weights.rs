// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Device weight pointer tables for DeepSeek V4 Flash backbone and 3-layer DSpark MTP drafter.
//!
//! All shapes, bitrates, layer schedules, and TP shards come from `ModelConfig` and `Exl3MoePlan`.

use dsv4_core::{Codebook, DevicePtr, EngineError, ModelConfig, Result};
use dsv4_exl3::MoeBankView;

/// Block-128×128 FP8 dense linear weight on device (`wgemm` `FMT=0` for decode + raw FP8/E8M0 for prefill).
#[derive(Debug, Clone, Copy)]
pub struct Fp8Block128View {
    pub wgemm_fp8: DevicePtr,
    pub raw_fp8: DevicePtr,
    pub marlin_scales_bf16: DevicePtr,
    pub raw_e8m0: DevicePtr,
    pub in_features: usize,
    pub out_features: usize,
}

/// `wfmt` FP6 (`e2m3rel32`, `FMT=1`), FP4 (`e2m1rel32`, `FMT=2`), or FP5 (`e2m2rel32`, `FMT=3`) dense linear weight on device.
#[derive(Debug, Clone, Copy)]
pub struct WfmtE2m3View {
    pub wgemm_codes: DevicePtr,
    pub wgemm_shifts: DevicePtr,
    pub marlin_scales_bf16: DevicePtr,
    pub raw_e8m0: DevicePtr,
    pub in_features: usize,
    pub out_features: usize,
    pub fmt: i32,
}

/// Stacked `wo_a` FP8 block-128×128 batched linear (`[groups, n_per_group, k]`) on V4 Flash.
#[derive(Debug, Clone, Copy)]
pub struct Fp8Block128BatchedView {
    pub wgemm_fp8: DevicePtr,
    pub raw_fp8: DevicePtr,
    pub marlin_scales_bf16: DevicePtr,
    pub raw_e8m0: DevicePtr,
    pub groups: usize,
    pub n_per_group: usize,
    pub k: usize,
}

/// Stacked `wo_a` `wfmt` batched linear (`[groups, n_per_group, k]`) on V4 Flash.
#[derive(Debug, Clone, Copy)]
pub struct WfmtE2m3BatchedView {
    pub fmt: i32,
    pub wgemm_codes: DevicePtr,
    pub wgemm_shifts: DevicePtr,
    pub marlin_scales_bf16: DevicePtr,
    pub raw_e8m0: DevicePtr,
    pub groups: usize,
    pub n_per_group: usize,
    pub k: usize,
}

/// Unified dense linear weight descriptor supporting FP8-128, `wfmt` FP6/FP5/FP4, and BF16.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight {
    Fp8Block128(Fp8Block128View),
    WfmtE2m3(WfmtE2m3View),
    Bf16 {
        ptr: DevicePtr,
        in_features: usize,
        out_features: usize,
    },
}

/// V4 Flash final-layer `hc_head_{fn,scale,base}` collapse weights.
#[derive(Debug, Clone, Copy)]
pub struct HcHeadWeights {
    pub fn_w: DevicePtr,
    pub scale: DevicePtr,
    pub base: DevicePtr,
}

/// Standalone dense shared-expert MLP (`w13 = [w1; w3]`, `w2`) for V4 Flash.
#[derive(Debug, Clone, Copy)]
pub struct SharedExpertDenseWeights {
    pub w13: LinearWeight,
    pub w2: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub struct MhcWeights {
    pub fn_w: DevicePtr,
    pub base: DevicePtr,
    pub scale: DevicePtr,
    pub norm_w: DevicePtr,
    /// When `true`, `fn_w` holds this rank's TP=2 half-width slice `[24, 2 * hidden]` FP32
    /// (`streams 0..1` on rank 0, `streams 2..3` on rank 1) for `mhc_compute_mixes_tp2_part`
    /// and RoCE piggybacking.
    pub fn_tp_sharded: bool,
    /// When `true`, `fn_w` stores BF16 `[24, 4 * hidden]` (`dsv4_exl3_mhc_compute_mixes_bf16`)
    /// instead of FP32 (`-50%` `hc_fn` DRAM reads on unsharded mHC).
    pub fn_is_bf16: bool,
    /// When non-null, `fn_w` stores per-row scaled FP8 E4M3FN `[24, 4 * hidden]` and `fn_scale`
    /// points to `[24]` FP32 row scales (`-75%` vs FP32 / `-50%` vs BF16 `hc_fn` DRAM reads).
    pub fn_scale: DevicePtr,
}

#[derive(Debug, Clone, Copy)]
pub struct CompressorWeights {
    pub wkv_bf16: DevicePtr,
    pub wgate_bf16: Option<DevicePtr>,
    /// Horizontally fused `[wkv (head_dim); optional wgate (head_dim); optional idx.weights_proj (index_n_heads)]`
    /// BF16 matrix (`DevicePtr::NULL` when unfused). `wkv_bf16`, `wgate_bf16`, and (when fused)
    /// `idx.weights_proj_bf16` are 256B-aligned sub-slice pointers into this single GPU allocation.
    pub fused_proj_bf16: DevicePtr,
    /// Total output rows of `fused_proj_bf16` (`0` when unfused).
    pub fused_proj_out_dim: usize,
    /// True when the trailing `index_n_heads` rows of `fused_proj_bf16` store this layer's
    /// `indexer.weights_proj`, letting the pipeline skip the standalone `weights_proj` GEMV.
    pub fused_includes_idx_weights: bool,
    pub norm_w: DevicePtr,
    pub compressed_kv_cache: DevicePtr,
    /// Per-layer FP32 compressor state ring (`[max_reqs, state_ring_capacity, 2 * head_dim]`)
    /// for `cr > 1` layers (`DevicePtr::NULL` in synthetic mock tests).
    pub state_ring: DevicePtr,
    /// Power-of-two capacity `>= max(8, prefill_chunk_size.next_power_of_two())` (`0` if mock).
    pub state_ring_capacity: usize,
    /// V4 Flash `ape` positional bias `[compress_ratio, coff * head_dim]` BF16/FP32.
    pub ape_bf16: DevicePtr,
    /// Compressor overlap factor (`2` for V4 C4, `1` for V4 C128).
    pub compress_offset: usize,
    /// V4 Flash TP=2 split: Rank 0 holds `[comp.wkv; idx_comp.wkv]` and Rank 1 holds
    /// `[comp.wgate; idx_comp.wgate]` in `fused_proj_bf16` (`fused_proj_out_dim` cols each).
    pub tp2_kv_gate_split: bool,
    /// Optional boot-quantized dense linear view (`WfmtE2m3` or `Fp8Block128`) of `fused_proj`
    /// for V4 Flash TP=2 split.
    pub fused_proj_linear: Option<LinearWeight>,
    /// True when `fused_proj` is horizontally fused into `layer.wq_a_wkv` (`[wq_a; wkv; comp.fused_proj]`)
    /// so `run_grouped_wq_a_wkv_and_norms` computes it in one GEMM and extracts it into `comp_tp_local_f32`.
    pub fused_into_wq_a_wkv: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexerWeights {
    pub weights_proj_bf16: DevicePtr,
    /// V4 Flash dense `wq_b` (`Fp8Block128` or `WfmtE2m3`).
    pub wq_b_linear: LinearWeight,
    /// Optional V4 Flash 128-dim C4 indexer compressor (`None` on `cr == 128` layers).
    pub idx_compressor: Option<CompressorWeights>,
    /// Indexer query heads resident on this TP rank: `index_n_heads / tp_size` (`16` at TP=2)
    /// under lossless `ColumnParallel`, or full `index_n_heads` (`32`) otherwise.
    pub wq_b_local_heads: usize,
    pub k_cache_fp8: DevicePtr,
}

#[derive(Debug, Clone)]
pub struct BackboneLayerWeights {
    pub layer_id: usize,
    pub attn_mhc: MhcWeights,
    pub ffn_mhc: MhcWeights,
    pub wq_a: LinearWeight,
    pub q_norm_w: DevicePtr,
    pub wkv: LinearWeight,
    /// Optional vertically fused `[wq_a; wkv]` (`[q_lora_rank + head_dim, hidden_size]`).
    pub wq_a_wkv: Option<LinearWeight>,
    pub kv_norm_w: DevicePtr,
    pub wq_b: LinearWeight,
    pub wo_a_fp8_batched: Option<Fp8Block128BatchedView>,
    pub wo_a_wfmt_batched: Option<WfmtE2m3BatchedView>,
    pub wo_b: LinearWeight,
    pub swa_kv_cache: DevicePtr,
    pub attn_sink: DevicePtr,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub router_w_bf16: DevicePtr,
    pub router_bias_f32: DevicePtr,
    pub router_bias_vl_f32: DevicePtr,
    /// V4 Flash hash MoE `tid2eid [vocab_size, topk]` I32 (`DevicePtr::NULL` on non-hash layers).
    pub tid2eid_i32: DevicePtr,
    pub moe_bank: MoeBankView,
    pub moe_codebook: Codebook,
    pub shared_experts: Option<SharedExpertDenseWeights>,
}

#[derive(Debug, Clone)]
pub struct DrafterLayerWeights {
    pub layer_id: usize,
    pub attn_mhc: MhcWeights,
    pub ffn_mhc: MhcWeights,
    pub wq_a: LinearWeight,
    pub q_norm_w: DevicePtr,
    pub wkv: LinearWeight,
    /// Optional vertically fused `[wq_a; wkv]` (`[q_lora_rank + head_dim, hidden_size]`).
    pub wq_a_wkv: Option<LinearWeight>,
    pub kv_norm_w: DevicePtr,
    pub wq_b: LinearWeight,
    pub wo_a_fp8_batched: Option<Fp8Block128BatchedView>,
    pub wo_a_wfmt_batched: Option<WfmtE2m3BatchedView>,
    pub wo_b: LinearWeight,
    pub swa_kv_cache: DevicePtr,
    pub attn_sink: DevicePtr,
    pub router_w_bf16: DevicePtr,
    pub router_bias_f32: DevicePtr,
    pub router_bias_vl_f32: DevicePtr,
    pub moe_bank: MoeBankView,
    pub moe_codebook: Codebook,
    pub shared_experts: Option<SharedExpertDenseWeights>,
}

#[derive(Debug, Clone)]
pub struct DrafterWeights {
    /// V4 Flash `main_proj` (`Fp8Block128` or `WfmtE2m3`).
    pub main_proj_linear: LinearWeight,
    /// Output channels of `main_proj_linear` resident on this TP rank: `hidden_size / tp_size`
    /// under lossless `ColumnParallel`, or full `hidden_size` otherwise.
    pub main_proj_out_dim_local: usize,
    pub main_norm_w: DevicePtr,
    pub layers: Vec<DrafterLayerWeights>,
    pub final_norm_w: DevicePtr,
    pub hc_head: Option<HcHeadWeights>,
    pub head: LinearWeight,
    pub markov_embed_bf16: DevicePtr,
    pub markov_head_bf16: DevicePtr,
    /// Stage-B L2-resident per-row FP8 E4M3FN or packed INT4 Markov head (`[local_vocab, markov_rank]`).
    pub markov_head_fp8: DevicePtr,
    /// Per-row FP32 dequantization scales (`[local_vocab]`) paired with `markov_head_fp8`.
    pub markov_head_scales: DevicePtr,
    /// `true` when `markov_head_fp8` stores packed symmetric INT4 (`-7..=7`), `false` for FP8 E4M3FN.
    pub markov_head_is_int4: bool,
    pub confidence_proj_bf16: Option<DevicePtr>,
    pub mask_token_id: u32,
}

/// Complete backbone + optional DSpark drafter weight descriptor table.
#[derive(Debug, Clone)]
pub struct ModelWeights {
    pub embed_tokens: DevicePtr,
    pub layers: Vec<BackboneLayerWeights>,
    pub final_norm_w: DevicePtr,
    pub hc_head: Option<HcHeadWeights>,
    pub lm_head: LinearWeight,
    pub drafter: Option<DrafterWeights>,
}

impl ModelWeights {
    /// Builds deterministic synthetic non-null pointer views derived from `ModelConfig` for mock/desk testing.
    pub fn synthetic_for_config(cfg: &ModelConfig, tp_size: usize) -> Result<Self> {
        cfg.validate()?;
        let tp = tp_size.max(1);
        let local_heads = cfg.local_attention_heads(tp)?;
        let local_o_groups = cfg.local_o_groups(tp)?;
        let heads_per_group = cfg.num_attention_heads / cfg.o_groups;
        let inter_local = cfg.moe_intermediate_size / tp;
        let local_vocab = cfg.vocab_size.div_ceil(tp);

        let mut next_ptr = 0x1000_0000u64;
        let mut bump = || {
            let p = DevicePtr(next_ptr);
            next_ptr += 0x1000;
            p
        };

        let make_fp8_linear = |bump: &mut dyn FnMut() -> DevicePtr,
                               in_f: usize,
                               out_f: usize| {
            LinearWeight::Fp8Block128(Fp8Block128View {
                wgemm_fp8: bump(),
                raw_fp8: bump(),
                marlin_scales_bf16: bump(),
                raw_e8m0: bump(),
                in_features: in_f,
                out_features: out_f,
            })
        };

        let make_wo_a_batched = |bump: &mut dyn FnMut() -> DevicePtr| Fp8Block128BatchedView {
            wgemm_fp8: bump(),
            raw_fp8: bump(),
            marlin_scales_bf16: bump(),
            raw_e8m0: bump(),
            groups: local_o_groups,
            n_per_group: cfg.o_lora_rank,
            k: heads_per_group * cfg.head_dim,
        };

        let make_mhc = |bump: &mut dyn FnMut() -> DevicePtr| MhcWeights {
            fn_w: bump(),
            base: bump(),
            scale: bump(),
            norm_w: bump(),
            fn_tp_sharded: false,
            fn_is_bf16: false,
            fn_scale: DevicePtr::NULL,
        };

        let make_bank = |bump: &mut dyn FnMut() -> DevicePtr,
                         num_experts: usize,
                         has_shared_slot: bool| MoeBankView {
            w13_trellis: bump(),
            w2_trellis: bump(),
            off1: bump(),
            off3: bump(),
            off2: bump(),
            k_gu: bump(),
            k_d: bump(),
            gu_suh: bump(),
            gu_svh: bump(),
            d_suh: bump(),
            d_svh: bump(),
            perm: bump(),
            num_experts,
            hidden: cfg.hidden_size,
            inter_local,
            has_shared_slot,
        };

        let embed_tokens = bump();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_id in 0..cfg.num_hidden_layers {
            let cr = cfg.compress_ratio(layer_id);
            let compressor = cfg.is_kv_source(layer_id).then(|| CompressorWeights {
                wkv_bf16: bump(),
                wgate_bf16: (cr > 1).then(&mut bump),
                fused_proj_bf16: DevicePtr::NULL,
                fused_proj_out_dim: 0,
                fused_includes_idx_weights: false,
                norm_w: bump(),
                compressed_kv_cache: bump(),
                state_ring: DevicePtr::NULL,
                state_ring_capacity: 0,
                ape_bf16: bump(),
                compress_offset: if cr == 4 { 2 } else { 1 },
                tp2_kv_gate_split: false,
                fused_proj_linear: None,
                fused_into_wq_a_wkv: false,
            });
            let indexer = cfg.is_index_source(layer_id).then(|| IndexerWeights {
                weights_proj_bf16: bump(),
                wq_b_linear: make_fp8_linear(
                    &mut bump,
                    cfg.q_lora_rank,
                    cfg.index_n_heads * cfg.index_head_dim,
                ),
                idx_compressor: None,
                wq_b_local_heads: cfg.index_n_heads,
                k_cache_fp8: bump(),
            });

            layers.push(BackboneLayerWeights {
                layer_id,
                attn_mhc: make_mhc(&mut bump),
                ffn_mhc: make_mhc(&mut bump),
                wq_a: make_fp8_linear(&mut bump, cfg.hidden_size, cfg.q_lora_rank),
                q_norm_w: bump(),
                wkv: make_fp8_linear(&mut bump, cfg.hidden_size, cfg.head_dim),
                wq_a_wkv: None,
                kv_norm_w: bump(),
                wq_b: make_fp8_linear(&mut bump, cfg.q_lora_rank, local_heads * cfg.head_dim),
                wo_a_fp8_batched: Some(make_wo_a_batched(&mut bump)),
                wo_a_wfmt_batched: None,
                wo_b: make_fp8_linear(
                    &mut bump,
                    local_o_groups * cfg.o_lora_rank,
                    cfg.hidden_size,
                ),
                swa_kv_cache: bump(),
                attn_sink: bump(),
                compressor,
                indexer,
                router_w_bf16: bump(),
                router_bias_f32: bump(),
                router_bias_vl_f32: bump(),
                tid2eid_i32: DevicePtr::NULL,
                moe_bank: make_bank(&mut bump, cfg.n_routed_experts, cfg.n_shared_experts > 0),
                moe_codebook: Codebook::Mcg,
                shared_experts: None,
            });
        }

        let final_norm_w = bump();
        let lm_head = make_fp8_linear(&mut bump, cfg.hidden_size, local_vocab);

        let drafter = if cfg.num_nextn_predict_layers > 0 {
            if cfg.dspark_n_routed_experts == 0 {
                return Err(EngineError::MissingField {
                    field: "dspark_n_routed_experts".to_owned(),
                });
            }
            let d_experts = cfg.dspark_n_routed_experts;
            let d_layers = (0..cfg.num_nextn_predict_layers)
                .map(|idx| DrafterLayerWeights {
                    layer_id: cfg.num_hidden_layers + idx,
                    attn_mhc: make_mhc(&mut bump),
                    ffn_mhc: make_mhc(&mut bump),
                    wq_a: make_fp8_linear(&mut bump, cfg.hidden_size, cfg.q_lora_rank),
                    q_norm_w: bump(),
                    wkv: make_fp8_linear(&mut bump, cfg.hidden_size, cfg.head_dim),
                    wq_a_wkv: None,
                    kv_norm_w: bump(),
                    wq_b: make_fp8_linear(&mut bump, cfg.q_lora_rank, local_heads * cfg.head_dim),
                    wo_a_fp8_batched: Some(make_wo_a_batched(&mut bump)),
                    wo_a_wfmt_batched: None,
                    wo_b: make_fp8_linear(
                        &mut bump,
                        local_o_groups * cfg.o_lora_rank,
                        cfg.hidden_size,
                    ),
                    swa_kv_cache: bump(),
                    attn_sink: bump(),
                    router_w_bf16: bump(),
                    router_bias_f32: bump(),
                    router_bias_vl_f32: bump(),
                    moe_bank: make_bank(&mut bump, d_experts, cfg.n_shared_experts > 0),
                    moe_codebook: Codebook::Mcg,
                    shared_experts: None,
                })
                .collect();

            let main_proj_out_dim_local =
                if tp > 1 && cfg.hidden_size % tp == 0 && (cfg.hidden_size / tp) % 32 == 0 {
                    cfg.hidden_size / tp
                } else {
                    cfg.hidden_size
                };
            Some(DrafterWeights {
                main_proj_linear: make_fp8_linear(
                    &mut bump,
                    3 * cfg.hidden_size,
                    main_proj_out_dim_local,
                ),
                main_proj_out_dim_local,
                main_norm_w: bump(),
                layers: d_layers,
                final_norm_w: bump(),
                hc_head: Some(HcHeadWeights {
                    fn_w: bump(),
                    scale: bump(),
                    base: bump(),
                }),
                head: make_fp8_linear(&mut bump, cfg.hidden_size, local_vocab),
                markov_embed_bf16: bump(),
                markov_head_bf16: bump(),
                markov_head_fp8: bump(),
                markov_head_scales: bump(),
                markov_head_is_int4: false,
                confidence_proj_bf16: Some(bump()),
                mask_token_id: 0,
            })
        } else {
            None
        };

        Ok(Self {
            embed_tokens,
            layers,
            final_norm_w,
            hc_head: Some(HcHeadWeights {
                fn_w: bump(),
                scale: bump(),
                base: bump(),
            }),
            lm_head,
            drafter,
        })
    }

    /// Marks synthetic KV-source compressor layers as horizontally fused
    /// `[comp.wkv; optional comp.wgate; optional idx.weights_proj]` for desk tests.
    pub fn with_compressor_fused_proj(mut self, cfg: &ModelConfig) -> Self {
        for layer in &mut self.layers {
            let has_idx = layer.indexer.is_some();
            if let Some(ref mut comp) = layer.compressor {
                let has_wgate = comp.wgate_bf16.is_some();
                comp.fused_proj_bf16 = comp.wkv_bf16;
                comp.fused_proj_out_dim = cfg.head_dim
                    + if has_wgate { cfg.head_dim } else { 0 }
                    + if has_idx { cfg.index_n_heads } else { 0 };
                comp.fused_includes_idx_weights = has_idx;
            }
        }
        self
    }

    /// Marks synthetic indexer layers as ColumnParallel (`wq_b_local_heads = index_n_heads / tp_size`)
    /// for TP>1 desk tests.
    pub fn with_indexer_col_parallel(mut self, cfg: &ModelConfig, tp_size: usize) -> Self {
        let tp = tp_size.max(1);
        if tp > 1
            && cfg.index_n_heads % tp == 0
            && ((cfg.index_n_heads / tp) * cfg.index_head_dim) % 32 == 0
        {
            let local_heads = cfg.index_n_heads / tp;
            for layer in &mut self.layers {
                if let Some(ref mut idx) = layer.indexer {
                    idx.wq_b_local_heads = local_heads;
                }
            }
        }
        self
    }

    /// Marks all `hc_{attn,ffn}_fn` weights as TP=2 half-width sharded
    /// (`fn_tp_sharded = true` on all backbone and drafter `attn_mhc` / `ffn_mhc`).
    pub fn with_mhc_fn_tp2_sharded(mut self, cfg: &ModelConfig, tp_size: usize) -> Self {
        if tp_size == 2 && cfg.hc_mult == 4 {
            for layer in &mut self.layers {
                layer.attn_mhc.fn_tp_sharded = true;
                layer.ffn_mhc.fn_tp_sharded = true;
            }
            if let Some(ref mut d) = self.drafter {
                for dl in &mut d.layers {
                    dl.attn_mhc.fn_tp_sharded = true;
                    dl.ffn_mhc.fn_tp_sharded = true;
                }
            }
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::ScratchArena;
    use dsv4_core::EngineConfig;

    #[test]
    fn synthetic_v4_flash_weights_and_arena_plan() {
        let cfg: ModelConfig = serde_json::from_str(
            r#"{
                "model_type": "deepseek_v4",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 4,
                "moe_intermediate_size": 2304,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "sliding_window": 128,
                "max_position_embeddings": 1048576,
                "rope_theta": 10000.0,
                "compress_rope_theta": 160000.0,
                "compress_ratios": [0, 0, 4, 128],
                "kv_source_layer_ids": [2, 3],
                "index_source_layer_ids": [2],
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "n_routed_experts": 384,
                "num_experts_per_tok": 6,
                "n_shared_experts": 1,
                "routed_scaling_factor": 1.5,
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 4,
                "num_nextn_predict_layers": 3
            }"#,
        )
        .unwrap();

        let weights = ModelWeights::synthetic_for_config(&cfg, 2)
            .unwrap()
            .with_compressor_fused_proj(&cfg)
            .with_indexer_col_parallel(&cfg, 2)
            .with_mhc_fn_tp2_sharded(&cfg, 2);
        assert_eq!(weights.layers.len(), 4);
        assert!(weights.hc_head.is_some());
        assert!(matches!(weights.lm_head, LinearWeight::Fp8Block128(_)));
        assert_eq!(weights.layers[0].moe_codebook, Codebook::Mcg);
        assert!(weights.layers[0].wo_a_fp8_batched.is_some());
        assert!(weights.layers[0].attn_mhc.fn_tp_sharded);
        assert_eq!(weights.layers[2].indexer.unwrap().wq_b_local_heads, 16);
        let drafter = weights.drafter.unwrap();
        assert_eq!(drafter.layers.len(), 3);
        assert_eq!(drafter.main_proj_out_dim_local, 2560);

        let eng = EngineConfig {
            tp_size: 2,
            ..EngineConfig::default()
        };
        let arena = ScratchArena::plan(&cfg, &eng, 256, 7, DevicePtr(0x2000_0000)).unwrap();
        assert!(arena.device_bytes > 0);
        assert_eq!(arena.inputs.input_ids.0 % 256, 0);
        assert_eq!(arena.inputs.candidate_blocks.0 % 256, 0);
    }
}
