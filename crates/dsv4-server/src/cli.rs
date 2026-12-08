// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! `dsv4-serve` CLI flags (zero hardcoded hostnames, IP addresses, or secrets).

use clap::Parser;
use dsv4_core::{EngineConfig, EngineError, LossyFlags, Result};
use dsv4_model::LiveEngineOptions;
use std::path::PathBuf;

#[derive(Debug, Clone, Parser)]
#[command(name = "dsv4-serve", about = "DeepSeek V4 Flash Rust+CUDA inference server")]
pub struct ServeCli {
    #[arg(long, alias = "model", env = "DSV4_MODEL_DIR")]
    pub model_dir: PathBuf,

    #[arg(long)]
    pub served_model_name: Option<String>,

    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    #[arg(long, default_value_t = 8000)]
    pub port: u16,

    /// Optional explicit `host:port` bind override (takes precedence over `--host`/`--port`).
    #[arg(long)]
    pub bind: Option<String>,

    #[arg(long, default_value_t = 1)]
    pub tp_size: usize,

    #[arg(long, default_value_t = 0)]
    pub tp_rank: usize,

    /// Rendezvous TCP address (`host:port`) required when `--tp-size > 1` (RoCE uses `port + 1`).
    #[arg(long, env = "DSV4_RENDEZVOUS")]
    pub rendezvous: Option<String>,

    /// CUDA device ordinal (default `0`).
    #[arg(long, default_value_t = 0)]
    pub device: i32,

    #[arg(long, default_value_t = 8)]
    pub max_num_seqs: usize,

    /// Hard `EdgeAgent` ceiling on total verify rows `sum_r (1 + k_r)` packed per step (default `24`,
    /// keeping `--max-num-seqs 6..8` inside `24`-row CUDA graphs with zero arena bloat).
    #[arg(long, env = "DSV4_MAX_VERIFY_ROWS", default_value_t = dsv4_model::DEFAULT_MAX_VERIFY_ROWS)]
    pub max_verify_rows: usize,

    /// Disable decode/verify 16-SM Green Context `side_stream` co-scheduling (`ffn_mhc ||
    /// router+MoE+AR`, deferred `attn_mhc || full attention+AR`, `drafter_ctx || lm_head`; enabled by default).
    #[arg(long, default_value_t = false)]
    pub no_coschedule_side_stream: bool,

    /// Optional explicit CPU DMA latency PM QoS target in microseconds (`< 0` disables; when
    /// omitted, `DSV4_PM_QOS_US` env var or default `20` µs applies).
    #[arg(long, allow_hyphen_values = true)]
    pub pm_qos_us: Option<i32>,

    #[arg(long, default_value_t = 32_768)]
    pub max_model_len: usize,

    /// Chunked prefill token batch size for idle-GPU cold prefills (default `4096`).
    #[arg(long, default_value_t = dsv4_model::DEFAULT_PREFILL_CHUNK_SIZE)]
    pub prefill_chunk_size: usize,

    /// Prefill chunk size used while active decode streams are waiting (`prefill-yield`, default `512`).
    #[arg(long, default_value_t = dsv4_model::DEFAULT_DECODE_YIELD_CHUNK_SIZE)]
    pub decode_yield_chunk_size: usize,

    #[arg(long, default_value_t = 12)]
    pub kv_cache_budget_gib: usize,

    /// Minimum free unified/GPU RAM headroom in GiB kept free after KV allocation (default `8.0`).
    #[arg(long, default_value_t = 8.0)]
    pub kv_headroom_gib: f64,

    #[arg(long, default_value_t = 64)]
    pub max_logprobs: usize,

    /// Disable CUDA Graph capture/replay for decode/verify & draft buckets (eager fallback).
    #[arg(long, default_value_t = false)]
    pub no_cuda_graphs: bool,

    /// Disable 3-layer DSpark MTP speculative decoding.
    #[arg(long, default_value_t = false)]
    pub no_spec: bool,

    /// Disable adaptive confidence depth gate (verify all `n_spec` draft tokens unconditionally).
    #[arg(long, alias = "no-confgate", default_value_t = false)]
    pub disable_depthgate: bool,

    /// Maximum DSpark draft block width `K` (`1..=10`; when unset, clamps checkpoint
    /// `dspark_block_size` to `7..=8`) decoupled from `--spec-tokens` / `--verify-cap` so adaptive
    /// `ConfGateMode::On` runs natively at `7..=8` by default.
    #[arg(long, env = "DSV4_DRAFT_TOKENS")]
    pub draft_tokens: Option<usize>,

    /// Pin DSpark verify cap to a fixed `0..=K` value (`ConfGateMode::Fixed(N)`) for per-cap cycle
    /// sweeps and shadow captures (kept backward-compatible for legacy `--spec-tokens 6|7|8`).
    #[arg(long, alias = "verify-cap", env = "DSV4_VERIFY_CAP")]
    pub spec_tokens: Option<usize>,

    /// Comma-separated verify-cycle cost table `C0,C1,...,CK` in ms (overrides shared `TP=1`/`TP=2` default prior GB10 `TP=2` fit).
    #[arg(long, env = "DSV4_CONF_COST")]
    pub confgate_costs: Option<String>,

    /// Comma-separated logistic calibration `a0,b0,...,a{K-1},b{K-1}` (overrides shared `TP=1`/`TP=2` default prior GB10 `K=7` fit).
    #[arg(long, env = "DSV4_CONF_COEF")]
    pub confgate_coef: Option<String>,

    /// Marginal per-draft-row cost multiplier for multi-request (`B >= 2`) joint confgate (overrides shared `TP=1`/`TP=2` default prior GB10 `TP=2` fit).
    #[arg(long, env = "DSV4_CONF_MULTI_SCALE")]
    pub confgate_multi_scale: Option<f32>,

    /// Explicit RoCE HCA device names (comma-separated or repeated; empty => auto-discover).
    #[arg(long, value_delimiter = ',')]
    pub roce_hcas: Vec<String>,

    /// Explicit RoCEv2 GID index (`None` => auto-select valid RoCEv2 GID).
    #[arg(long)]
    pub roce_gid_index: Option<u32>,

    /// Move other process threads off the RDMA proxy CPU core during init.
    #[arg(long, default_value_t = false)]
    pub isolate_proxy_cpu: bool,

    #[arg(long = "lossy-wide-down-tile", alias = "wide-down-tile", default_value_t = false)]
    pub lossy_wide_down_tile: bool,

    #[arg(long = "lossy-union-top5", alias = "union-top5", default_value_t = false)]
    pub lossy_union_top5: bool,

    /// Compatibility no-op (alias `--per-req-verify-cap`): the current production scheduler always
    /// applies per-request verification caps directly.
    #[arg(
        long = "lossy-per-req-verify-cap",
        alias = "per-req-verify-cap",
        default_value_t = false
    )]
    pub lossy_per_req_verify_cap: bool,

    /// Optional `wfmt` FP6 (`e2m3rel32`) overlay `wfmt.json` path for V4 Flash dense linears.
    #[arg(long, env = "DSV4_WFMT")]
    pub wfmt: Option<PathBuf>,
}

impl ServeCli {
    pub fn bind_addr(&self) -> String {
        self.bind
            .clone()
            .unwrap_or_else(|| format!("{}:{}", self.host, self.port))
    }

    pub fn into_engine_config(&self) -> Result<EngineConfig> {
        if self.max_logprobs == 0 || self.max_logprobs > 64 {
            return Err(EngineError::Config {
                field: "max_logprobs".to_owned(),
                reason: format!("must be in 1..=64, got {}", self.max_logprobs),
            });
        }
        if self.tp_size > 1 && self.rendezvous.as_deref().unwrap_or("").is_empty() {
            return Err(EngineError::MissingField {
                field: "rendezvous (required when --tp-size > 1)".to_owned(),
            });
        }
        let served_model_id = self
            .served_model_name
            .clone()
            .unwrap_or_else(|| "deepseek-v4-flash".to_owned());
        let cfg = EngineConfig {
            model_dir: self.model_dir.clone(),
            served_model_id,
            tp_size: self.tp_size,
            tp_rank: self.tp_rank,
            max_model_len: self.max_model_len,
            max_num_seqs: self.max_num_seqs,
            kv_cache_budget_bytes: self.kv_cache_budget_gib.saturating_mul(1024 * 1024 * 1024),
            enable_depthgate: !self.disable_depthgate,
            bind_addr: self.bind_addr(),
            lossy: LossyFlags {
                wide_down_tile: self.lossy_wide_down_tile,
                union_top5: self.lossy_union_top5,
                per_req_verify_cap: self.lossy_per_req_verify_cap,
            },
            ..EngineConfig::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn into_live_options(&self) -> Result<LiveEngineOptions> {
        let engine_cfg = self.into_engine_config()?;
        let confgate_costs = self
            .confgate_costs
            .as_deref()
            .map(dsv4_model::parse_confgate_costs)
            .transpose()?;
        let confgate_coef = self
            .confgate_coef
            .as_deref()
            .map(dsv4_model::parse_confgate_coef)
            .transpose()?;
        let opts = LiveEngineOptions {
            engine_cfg,
            rendezvous: self.rendezvous.clone(),
            device: self.device,
            prefill_chunk_size: self.prefill_chunk_size,
            decode_yield_chunk_size: self.decode_yield_chunk_size,
            kv_headroom_gib: self.kv_headroom_gib,
            enable_cuda_graphs: !self.no_cuda_graphs,
            enable_spec: !self.no_spec,
            draft_tokens: self.draft_tokens,
            confgate_fixed_cap: self.spec_tokens,
            confgate_costs,
            confgate_coef,
            confgate_multi_scale: self.confgate_multi_scale,
            roce_hcas: self.roce_hcas.clone(),
            roce_gid_index: self.roce_gid_index,
            isolate_proxy_cpu: self.isolate_proxy_cpu,
            max_verify_rows: self.max_verify_rows,
            coschedule_side_stream: !self.no_coschedule_side_stream,
            green_ctx_sms: dsv4_model::parse_green_ctx_sms_env(),
            pm_qos_us: self.pm_qos_us,
            wfmt_path: self.wfmt.clone(),
        };
        opts.validate()?;
        Ok(opts)
    }
}
