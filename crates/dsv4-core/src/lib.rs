// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

pub mod config;
pub mod error;
pub mod metrics;
pub mod plan;
pub mod tensor;

pub use config::{EngineConfig, LossyFlags, ModelConfig, QuantizationConfig};
pub use error::{EngineError, Result};
pub use metrics::MetricsRegistry;
pub use plan::{
    shard_slices, tp_shard, trellis_shape, trellis_words, BankLayout, BitRate, Codebook,
    Exl3MoePlan, ExpertBits, KGroup, LayerPlan, MoEProj, ShardSlices,
};
pub use tensor::{
    DType, DevicePtr, TensorDesc, DEFAULT_DECODE_GRAPH_SIZES, INDEXER_K_BYTES_PER_ROW,
    SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::ALIGN_WORDS;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn sample_model_config_json() -> &'static str {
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
            "compress_ratios": [0, 0, 4, 128, 0],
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
            "hc_post_alpha": 2.0,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6
        }"#
    }

    #[test]
    fn model_config_schedules_and_tp_sharding() {
        let cfg: ModelConfig = serde_json::from_str(sample_model_config_json()).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.compress_ratio(0), 0);
        assert_eq!(cfg.compress_ratio(2), 4);
        assert_eq!(cfg.compress_ratio(3), 128);
        assert_eq!(cfg.kv_source_for(1), None);
        assert_eq!(cfg.kv_source_for(2), Some(2));
        assert_eq!(cfg.kv_source_for(3), Some(3));
        assert_eq!(cfg.index_source_for(2), Some(2));
        assert_eq!(cfg.index_source_for(3), None);
        assert_eq!(cfg.local_attention_heads(2).unwrap(), 32);
        assert_eq!(cfg.local_o_groups(2).unwrap(), 4);
    }

    #[test]
    fn exl3_plan_compact_and_bank_layout() {
        let k2 = BitRate::from_half_steps(4).unwrap();
        let k25 = BitRate::from_half_steps(5).unwrap();
        let k3 = BitRate::from_half_steps(6).unwrap();
        let k4 = BitRate::from_half_steps(8).unwrap();

        let mut layers = BTreeMap::new();
        layers.insert(
            0,
            LayerPlan::build(
                0,
                vec![
                    ExpertBits { k_gu: k4, k_d: k4 },
                    ExpertBits { k_gu: k2, k_d: k2 },
                    ExpertBits {
                        k_gu: k25,
                        k_d: k25,
                    },
                    ExpertBits { k_gu: k3, k_d: k3 },
                ],
            ),
        );
        layers.insert(
            1,
            LayerPlan::build(
                1,
                vec![
                    ExpertBits { k_gu: k2, k_d: k2 },
                    ExpertBits { k_gu: k3, k_d: k2 },
                    ExpertBits { k_gu: k2, k_d: k3 },
                    ExpertBits { k_gu: k4, k_d: k3 },
                ],
            ),
        );
        let mut drafter_layers = BTreeMap::new();
        drafter_layers.insert(
            2,
            LayerPlan::build(
                2,
                vec![
                    ExpertBits { k_gu: k3, k_d: k3 },
                    ExpertBits { k_gu: k3, k_d: k3 },
                ],
            ),
        );

        let plan = Exl3MoePlan {
            num_layers: 2,
            num_experts: 4,
            hidden_size: 5120,
            moe_intermediate_size: 2304,
            codebook: Codebook::Mul1,
            base_model: None,
            layers,
            drafter_num_experts: 2,
            drafter_layers,
        };

        let l0 = plan.layer(0).unwrap();
        assert_eq!(l0.groups.len(), 4);
        // Sorted by (k_gu, k_d, id): K2 (expert 1), K2.5 (expert 2), K3 (expert 3), K4 (expert 0)
        assert_eq!(l0.inv_perm, vec![1, 2, 3, 0]);
        assert_eq!(l0.perm, vec![3, 0, 1, 2]);

        // TP=1 and TP=2 both valid (2304/2 = 1152, divisible by 128); TP=4 invalid (576 % 128 != 0)
        assert!(plan.bank_layout(0, 1).is_ok());
        let bl_tp2 = plan.bank_layout(0, 2).unwrap();
        assert_eq!(bl_tp2.inter_local, 1152);
        assert_eq!(bl_tp2.off_w1[0] % ALIGN_WORDS, 0);
        assert_eq!(bl_tp2.off_w3[0] % ALIGN_WORDS, 0);
        assert!(plan.bank_layout(0, 4).is_err());
        assert!(plan.layer(2).is_some());
    }

    #[test]
    fn lossy_flags_default_off_and_engine_config_validates() {
        let lossy = LossyFlags::default();
        assert!(!lossy.wide_down_tile);
        assert!(!lossy.union_top5);
        assert!(!lossy.per_req_verify_cap);

        let mut eng = EngineConfig::default();
        assert_eq!(eng.served_model_id, "deepseek-v4-flash");
        assert_eq!(eng.bind_addr, "127.0.0.1:8000");
        assert!(eng.validate().is_err());
        eng.model_dir = PathBuf::from("/tmp/model");
        eng.tp_size = 2;
        eng.tp_rank = 1;
        eng.validate().unwrap();
    }

    #[test]
    fn metrics_prometheus_contract_fields() {
        let reg = MetricsRegistry::new();
        reg.generation_tokens_total
            .fetch_add(42, std::sync::atomic::Ordering::Relaxed);
        let text = reg.render_prometheus();
        assert!(text.contains("vllm:num_requests_running 0\n"));
        assert!(text.contains("vllm:num_requests_waiting 0\n"));
        assert!(text.contains("vllm:generation_tokens_total 42\n"));
        assert!(text.contains("vllm:prefix_cache_queries_total 0\n"));
        assert!(text.contains("vllm:spec_decode_num_accepted_tokens_total 0\n"));
    }
}
