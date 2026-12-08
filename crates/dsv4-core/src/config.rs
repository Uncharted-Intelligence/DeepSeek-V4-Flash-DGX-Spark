// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::error::{EngineError, Result};
use crate::tensor::DEFAULT_DECODE_GRAPH_SIZES;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// DeepSeek V4 Flash model configuration parsed directly from checkpoint `config.json`.
/// Fails loudly if required dimensions or schedules are missing or inconsistent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model_type: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub moe_intermediate_size: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_one")]
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    #[serde(default = "default_o_groups")]
    pub o_groups: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub compress_ratios: Vec<usize>,
    #[serde(default)]
    pub kv_source_layer_ids: Vec<usize>,
    #[serde(default)]
    pub index_source_layer_ids: Vec<usize>,
    #[serde(default = "default_cand_blocks")]
    pub candidate_topk_blocks: usize,
    #[serde(default = "default_cand_block_size")]
    pub candidate_block_size: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f64,
    pub hc_mult: usize,
    #[serde(default = "default_hc_post_alpha")]
    pub hc_post_alpha: f32,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f64,
    #[serde(default)]
    pub num_hash_layers: usize,
    #[serde(default)]
    pub dspark_n_routed_experts: usize,
    #[serde(default)]
    pub dspark_num_experts_per_tok: usize,
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i64,
    pub quantization_config: Option<QuantizationConfig>,
}

const fn default_one() -> usize {
    1
}
const fn default_o_groups() -> usize {
    8
}
const fn default_cand_blocks() -> usize {
    2048
}
const fn default_cand_block_size() -> usize {
    8
}
const fn default_hc_post_alpha() -> f32 {
    2.0
}
const fn default_image_token_id() -> i64 {
    129_264
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub quant_method: String,
}

impl ModelConfig {
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|e| EngineError::Config {
            field: path.display().to_string(),
            reason: e.to_string(),
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_hidden_layers == 0 || self.hidden_size == 0 || self.vocab_size == 0 {
            return Err(EngineError::Config {
                field: "model dimensions".to_owned(),
                reason: "layers, hidden_size, and vocab_size must be > 0".to_owned(),
            });
        }
        if self.compress_ratios.len() < self.num_hidden_layers {
            return Err(EngineError::Config {
                field: "compress_ratios".to_owned(),
                reason: format!(
                    "expected >= {} entries, got {}",
                    self.num_hidden_layers,
                    self.compress_ratios.len()
                ),
            });
        }
        if self.num_hash_layers > self.num_hidden_layers {
            return Err(EngineError::Config {
                field: "num_hash_layers".to_owned(),
                reason: format!(
                    "num_hash_layers ({}) exceeds num_hidden_layers ({})",
                    self.num_hash_layers, self.num_hidden_layers
                ),
            });
        }
        if self.o_groups == 0 || self.num_attention_heads % self.o_groups != 0 {
            return Err(EngineError::Config {
                field: "o_groups".to_owned(),
                reason: format!(
                    "num_attention_heads ({}) must be divisible by o_groups ({})",
                    self.num_attention_heads, self.o_groups
                ),
            });
        }
        if self.hc_mult == 0 {
            return Err(EngineError::Config {
                field: "hc_mult".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        Ok(())
    }

    pub fn is_hash_moe_layer(&self, layer: usize) -> bool {
        layer < self.num_hash_layers
    }

    pub fn compress_ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    pub fn is_kv_source(&self, layer: usize) -> bool {
        self.kv_source_layer_ids.contains(&layer)
    }

    pub fn is_index_source(&self, layer: usize) -> bool {
        self.index_source_layer_ids.contains(&layer)
    }

    pub fn kv_source_for(&self, layer: usize) -> Option<usize> {
        self.is_kv_source(layer).then_some(layer)
    }

    pub fn index_source_for(&self, layer: usize) -> Option<usize> {
        self.is_index_source(layer).then_some(layer)
    }

    pub fn local_attention_heads(&self, tp_size: usize) -> Result<usize> {
        if tp_size == 0 || self.num_attention_heads % tp_size != 0 {
            return Err(EngineError::Topology {
                tp_size,
                tp_rank: 0,
                reason: format!(
                    "num_attention_heads ({}) not divisible by tp_size ({tp_size})",
                    self.num_attention_heads
                ),
            });
        }
        Ok(self.num_attention_heads / tp_size)
    }

    pub fn local_o_groups(&self, tp_size: usize) -> Result<usize> {
        if tp_size == 0 || self.o_groups % tp_size != 0 {
            return Err(EngineError::Topology {
                tp_size,
                tp_rank: 0,
                reason: format!(
                    "o_groups ({}) not divisible by tp_size ({tp_size})",
                    self.o_groups
                ),
            });
        }
        Ok(self.o_groups / tp_size)
    }
}

/// Phase-2 lossy frontier CLI flags (`LossyFlags`). CLI flags default `false`, while runtime
/// defaults (`DSV4_FP6=on`, `DSV4_ONLINE_E2M3=1`, `DSV4_UNION_TOP5=on`,
/// `DSV4_DRAFTER_UNION_MODE=1`) enable output-changing speedups unless overridden as separate
/// `KEY=value` lines in the env file (`DSV4_UNION_TOP5=0`, `DSV4_DRAFTER_UNION_MODE=0`,
/// `DSV4_FP6=off`, `DSV4_ONLINE_E2M3=0`; `--wfmt` / `DSV4_WFMT` overrides `DSV4_FP6=off`).
/// Even with those four disabled, independent boot-time conversion and fallback controls such as
/// `DSV4_TARGET_FP8_HEAD`, `DSV4_FP8_MHC`, `DSV4_FP8_COMP`, and `DSV4_BF16_MHC` remain active by
/// default; exact output equivalence with the base weights is unmeasured and not guaranteed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossyFlags {
    pub wide_down_tile: bool,
    pub union_top5: bool,
    /// Compatibility no-op for `--lossy-per-req-verify-cap` (alias `--per-req-verify-cap`):
    /// the current production scheduler always applies per-request verification caps directly.
    pub per_req_verify_cap: bool,
}

/// Runtime engine & cluster configuration (never embeds hardcoded SSH/machine endpoints in git).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub served_model_id: String,
    pub tp_size: usize,
    pub tp_rank: usize,
    pub max_model_len: usize,
    pub max_num_seqs: usize,
    pub kv_cache_budget_bytes: usize,
    pub decode_graph_sizes: Vec<usize>,
    pub roce_hcas: Vec<String>,
    pub roce_gid_index: u32,
    pub roce_max_bytes: usize,
    pub proxy_cpu_core: Option<usize>,
    pub enable_depthgate: bool,
    pub enable_thinking_default: bool,
    pub bind_addr: String,
    pub lossy: LossyFlags,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            served_model_id: "deepseek-v4-flash".to_owned(),
            tp_size: 1,
            tp_rank: 0,
            max_model_len: 262_144,
            max_num_seqs: 8,
            kv_cache_budget_bytes: 12 * 1024 * 1024 * 1024,
            decode_graph_sizes: DEFAULT_DECODE_GRAPH_SIZES.to_vec(),
            roce_hcas: Vec::new(),
            roce_gid_index: 3,
            roce_max_bytes: 2 * 1024 * 1024,
            proxy_cpu_core: None,
            enable_depthgate: true,
            enable_thinking_default: false,
            bind_addr: "127.0.0.1:8000".to_owned(),
            lossy: LossyFlags::default(),
        }
    }
}

impl EngineConfig {
    pub fn validate(&self) -> Result<()> {
        if self.model_dir.as_os_str().is_empty() {
            return Err(EngineError::MissingField {
                field: "model_dir".to_owned(),
            });
        }
        if self.tp_size == 0 || self.tp_rank >= self.tp_size {
            return Err(EngineError::Topology {
                tp_size: self.tp_size,
                tp_rank: self.tp_rank,
                reason: "tp_size must be >= 1 and tp_rank < tp_size".to_owned(),
            });
        }
        if self.max_model_len == 0 || self.max_num_seqs == 0 {
            return Err(EngineError::Config {
                field: "max_model_len/max_num_seqs".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        Ok(())
    }
}
