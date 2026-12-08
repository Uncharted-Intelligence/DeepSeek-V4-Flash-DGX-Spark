// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{BitRate, Codebook, EngineError, Exl3MoePlan, ExpertBits, LayerPlan, ModelConfig, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Extra DeepSeek V4 Flash checkpoint fields present in HuggingFace `config.json` beyond `ModelConfig`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dsv4ExtendedConfig {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
}

/// Parses `config.json` in either flat `ModelConfig` shape or nested HuggingFace V4 Flash shape
/// (`text_config` + top-level `quantization_config` / special token IDs).
pub fn parse_model_config_str(raw: &str, source_label: &str) -> Result<ModelConfig> {
    let mut root: serde_json::Value =
        serde_json::from_str(raw).map_err(|e| EngineError::Config {
            field: source_label.to_owned(),
            reason: e.to_string(),
        })?;

    let merged = normalize_config_value(&mut root)?;
    let cfg: ModelConfig = serde_json::from_value(merged).map_err(|e| EngineError::Config {
        field: source_label.to_owned(),
        reason: e.to_string(),
    })?;
    cfg.validate()?;
    Ok(cfg)
}

/// Parses `config.json` from `model_dir` into `ModelConfig`.
pub fn load_model_config(model_dir: &Path) -> Result<ModelConfig> {
    let path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&path).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    parse_model_config_str(&raw, &path.display().to_string())
}

/// Parses extended DeepSeek V4 Flash metadata (DSpark drafter fields, token IDs)
/// from `model_dir/config.json`. Missing required fields fail loudly with the field name.
pub fn load_extended_config(model_dir: &Path) -> Result<Dsv4ExtendedConfig> {
    let path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&path).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    parse_extended_config_str(&raw, &path.display().to_string())
}

pub fn parse_extended_config_str(raw: &str, source_label: &str) -> Result<Dsv4ExtendedConfig> {
    let root: serde_json::Value = serde_json::from_str(raw).map_err(|e| EngineError::Config {
        field: source_label.to_owned(),
        reason: e.to_string(),
    })?;
    let text = root.get("text_config").unwrap_or(&root);

    let get_u64_opt = |key: &str| -> Result<Option<u64>> {
        match text.get(key).or_else(|| root.get(key)) {
            Some(v) => v.as_u64().map(Some).ok_or_else(|| EngineError::Config {
                field: key.to_owned(),
                reason: format!("expected unsigned integer, got {v}"),
            }),
            None => Ok(None),
        }
    };

    let get_u64_req = |key: &str| -> Result<u64> {
        get_u64_opt(key)?.ok_or_else(|| EngineError::MissingField {
            field: key.to_owned(),
        })
    };

    let get_usize_vec_opt = |key: &str| -> Result<Option<Vec<usize>>> {
        match text.get(key).or_else(|| root.get(key)) {
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| EngineError::Config {
                            field: key.to_owned(),
                            reason: format!("expected integer element, got {v}"),
                        })
                })
                .collect::<Result<Vec<_>>>()
                .map(Some),
            Some(other) => Err(EngineError::Config {
                field: key.to_owned(),
                reason: format!("expected array, got {other}"),
            }),
            None => Ok(None),
        }
    };

    let get_usize_vec_req = |key: &str| -> Result<Vec<usize>> {
        get_usize_vec_opt(key)?.ok_or_else(|| EngineError::MissingField {
            field: key.to_owned(),
        })
    };

    let bos_token_id = get_u64_req("bos_token_id")? as u32;
    let eos_token_id = get_u64_req("eos_token_id")? as u32;
    let pad_token_id = get_u64_opt("pad_token_id")?.map(|v| v as u32).unwrap_or(eos_token_id);

    let num_mtp = get_u64_opt("num_nextn_predict_layers")?.unwrap_or(0);
    let (dspark_block_size, dspark_noise_token_id, dspark_target_layer_ids, dspark_markov_rank) =
        if num_mtp > 0 {
            (
                get_u64_req("dspark_block_size")? as usize,
                get_u64_req("dspark_noise_token_id")? as u32,
                get_usize_vec_req("dspark_target_layer_ids")?,
                get_u64_req("dspark_markov_rank")? as usize,
            )
        } else {
            (
                get_u64_opt("dspark_block_size")?.unwrap_or(0) as usize,
                get_u64_opt("dspark_noise_token_id")?.unwrap_or(0) as u32,
                get_usize_vec_opt("dspark_target_layer_ids")?.unwrap_or_default(),
                get_u64_opt("dspark_markov_rank")?.unwrap_or(0) as usize,
            )
        };

    Ok(Dsv4ExtendedConfig {
        bos_token_id,
        eos_token_id,
        pad_token_id,
        dspark_block_size,
        dspark_noise_token_id,
        dspark_target_layer_ids,
        dspark_markov_rank,
    })
}

/// Synthesizes and validates `Exl3MoePlan` from `model_dir/quantize_config.json`.
pub fn load_and_validate_exl3_plan(model_dir: &Path, cfg: &ModelConfig) -> Result<Exl3MoePlan> {
    let qcfg_path = model_dir.join("quantize_config.json");
    if !qcfg_path.exists() {
        return Err(EngineError::Io {
            path: qcfg_path.display().to_string(),
            reason: "quantize_config.json not found".to_owned(),
        });
    }
    let plan = synthesize_plan_from_quantize_config(&qcfg_path, cfg)?;

    if plan.num_layers != cfg.num_hidden_layers {
        return Err(EngineError::Plan(format!(
            "plan num_layers ({}) != config num_hidden_layers ({})",
            plan.num_layers, cfg.num_hidden_layers
        )));
    }
    if plan.hidden_size != cfg.hidden_size {
        return Err(EngineError::Plan(format!(
            "plan hidden_size ({}) != config hidden_size ({})",
            plan.hidden_size, cfg.hidden_size
        )));
    }
    if plan.moe_intermediate_size != cfg.moe_intermediate_size {
        return Err(EngineError::Plan(format!(
            "plan moe_intermediate_size ({}) != config moe_intermediate_size ({})",
            plan.moe_intermediate_size, cfg.moe_intermediate_size
        )));
    }
    if plan.num_experts != cfg.n_routed_experts {
        return Err(EngineError::Plan(format!(
            "plan num_experts ({}) != config n_routed_experts ({})",
            plan.num_experts, cfg.n_routed_experts
        )));
    }

    Ok(plan)
}

fn synthesize_plan_from_quantize_config(qcfg_path: &Path, cfg: &ModelConfig) -> Result<Exl3MoePlan> {
    let raw = std::fs::read_to_string(qcfg_path).map_err(|e| EngineError::Io {
        path: qcfg_path.display().to_string(),
        reason: e.to_string(),
    })?;
    let root: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| EngineError::Plan(e.to_string()))?;

    let method = root
        .get("quant_method")
        .or_else(|| root.get("method"))
        .and_then(|v| v.as_str())
        .unwrap_or("exl3");
    if method != "exl3" {
        return Err(EngineError::Plan(format!(
            "unsupported quantize_config.json method {method:?}"
        )));
    }

    let codebook = match root.get("codebook").and_then(|v| v.as_str()).unwrap_or("mcg") {
        "mcg" => Codebook::Mcg,
        "mul1" => Codebook::Mul1,
        other => {
            return Err(EngineError::Plan(format!(
                "unsupported quantize_config.json codebook {other:?}"
            )));
        }
    };
    let default_bits = root.get("bits").and_then(|v| v.as_f64()).unwrap_or(2.0);
    let default_k = BitRate::from_f64(default_bits)?;

    let mut backbone_bits: Vec<Vec<(Option<BitRate>, Option<BitRate>)>> =
        vec![vec![(None, None); cfg.n_routed_experts]; cfg.num_hidden_layers];
    let mut mtp_bits: BTreeMap<usize, Vec<(Option<BitRate>, Option<BitRate>)>> = BTreeMap::new();
    let dspark_experts = if cfg.dspark_n_routed_experts > 0 {
        cfg.dspark_n_routed_experts
    } else {
        cfg.n_routed_experts
    };

    if let Some(ts) = root.get("tensor_storage").and_then(|v| v.as_object()) {
        for (name, entry) in ts {
            let bpw = entry
                .get("bits_per_weight")
                .and_then(|v| v.as_f64())
                .unwrap_or(default_bits);
            let k = BitRate::from_f64(bpw)?;
            if let Some(rest) = name.strip_prefix("model.layers.") {
                let mut it = rest.split('.');
                let Some(lid_s) = it.next() else { continue };
                let Some("mlp") = it.next() else { continue };
                let Some("experts") = it.next() else { continue };
                let Some(eid_s) = it.next() else { continue };
                let Some(proj) = it.next() else { continue };
                if let (Ok(lid), Ok(eid)) = (lid_s.parse::<usize>(), eid_s.parse::<usize>()) {
                    if lid < cfg.num_hidden_layers && eid < cfg.n_routed_experts {
                        match proj {
                            "gate_proj" | "up_proj" => backbone_bits[lid][eid].0 = Some(k),
                            "down_proj" => backbone_bits[lid][eid].1 = Some(k),
                            _ => {}
                        }
                    }
                }
            } else if let Some(rest) = name.strip_prefix("mtp.") {
                let mut it = rest.split('.');
                let Some(mid_s) = it.next() else { continue };
                let Some("mlp") = it.next() else { continue };
                let Some("experts") = it.next() else { continue };
                let Some(eid_s) = it.next() else { continue };
                let Some(proj) = it.next() else { continue };
                if let (Ok(mid), Ok(eid)) = (mid_s.parse::<usize>(), eid_s.parse::<usize>()) {
                    if eid < dspark_experts {
                        let vec = mtp_bits
                            .entry(mid)
                            .or_insert_with(|| vec![(None, None); dspark_experts]);
                        match proj {
                            "gate_proj" | "up_proj" => vec[eid].0 = Some(k),
                            "down_proj" => vec[eid].1 = Some(k),
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let mut layers = BTreeMap::new();
    for (lid, slots) in backbone_bits.into_iter().enumerate() {
        let bits = slots
            .into_iter()
            .map(|(gu, dn)| ExpertBits {
                k_gu: gu.unwrap_or(default_k),
                k_d: dn.unwrap_or(default_k),
            })
            .collect();
        layers.insert(lid, LayerPlan::build(lid, bits));
    }

    let mut drafter_layers = BTreeMap::new();
    for (mid, slots) in mtp_bits {
        let lid = cfg.num_hidden_layers + mid;
        let bits = slots
            .into_iter()
            .map(|(gu, dn)| ExpertBits {
                k_gu: gu.unwrap_or(default_k),
                k_d: dn.unwrap_or(default_k),
            })
            .collect();
        drafter_layers.insert(lid, LayerPlan::build(lid, bits));
    }
    let drafter_num_experts = if drafter_layers.is_empty() {
        0
    } else {
        dspark_experts
    };

    Ok(Exl3MoePlan {
        num_layers: cfg.num_hidden_layers,
        num_experts: cfg.n_routed_experts,
        hidden_size: cfg.hidden_size,
        moe_intermediate_size: cfg.moe_intermediate_size,
        codebook,
        base_model: None,
        layers,
        drafter_num_experts,
        drafter_layers,
    })
}

fn normalize_config_value(root: &mut serde_json::Value) -> Result<serde_json::Value> {
    let root_obj = root.as_object().ok_or_else(|| EngineError::Config {
        field: "config.json".to_owned(),
        reason: "expected top-level JSON object".to_owned(),
    })?;

    let mut out = if let Some(text) = root_obj.get("text_config").and_then(|v| v.as_object()) {
        let mut merged = text.clone();
        // Propagate top-level fields that sit outside `text_config` in HF checkpoints.
        for key in ["quantization_config", "image_token_id"] {
            if !merged.contains_key(key) {
                if let Some(val) = root_obj.get(key) {
                    merged.insert(key.to_owned(), val.clone());
                }
            }
        }
        merged
    } else {
        root_obj.clone()
    };

    // HF checkpoints omit `hc_post_alpha` (architecture default 2.0).
    out.entry("hc_post_alpha".to_owned())
        .or_insert_with(|| serde_json::json!(2.0));

    // V4 Flash (0731) omits `kv_source_layer_ids`, `index_source_layer_ids`,
    // `dspark_n_routed_experts`, and `dspark_num_experts_per_tok`. Derive them from `compress_ratios`.
    let has_explicit_kv_sources = out
        .get("kv_source_layer_ids")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    let has_explicit_idx_sources = out
        .get("index_source_layer_ids")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());

    if !has_explicit_kv_sources || !has_explicit_idx_sources {
        let num_layers = out
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let (kv_srcs, idx_srcs) = if let Some(crs) = out.get("compress_ratios").and_then(|v| v.as_array()) {
            let kv = (!has_explicit_kv_sources).then(|| {
                crs.iter()
                    .take(num_layers)
                    .enumerate()
                    .filter_map(|(i, v)| v.as_u64().filter(|&r| r > 0).map(|_| i))
                    .collect::<Vec<usize>>()
            });
            let idx = (!has_explicit_idx_sources).then(|| {
                crs.iter()
                    .take(num_layers)
                    .enumerate()
                    .filter_map(|(i, v)| v.as_u64().filter(|&r| r == 4).map(|_| i))
                    .collect::<Vec<usize>>()
            });
            (kv, idx)
        } else {
            (None, None)
        };
        if let Some(kv_srcs) = kv_srcs {
            out.insert("kv_source_layer_ids".to_owned(), serde_json::json!(kv_srcs));
        }
        if let Some(idx_srcs) = idx_srcs {
            out.insert(
                "index_source_layer_ids".to_owned(),
                serde_json::json!(idx_srcs),
            );
        }
    }

    if out
        .get("dspark_n_routed_experts")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        == 0
    {
        if let Some(n) = out.get("n_routed_experts").cloned() {
            out.insert("dspark_n_routed_experts".to_owned(), n);
        }
    }
    if out
        .get("dspark_num_experts_per_tok")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        == 0
    {
        if let Some(k) = out.get("num_experts_per_tok").cloned() {
            out.insert("dspark_num_experts_per_tok".to_owned(), k);
        }
    }

    Ok(serde_json::Value::Object(out))
}
