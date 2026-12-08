// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

pub mod arena;
pub mod cuda_graph;
pub mod drafter;
pub mod kv_cache;
pub mod live;
pub mod mock;
pub mod pipeline;
pub mod runtime;
pub mod scheduler;
pub mod swa_cache;
pub mod tp;
pub mod weights;

#[cfg(test)]
mod host_pipeline_tests;
#[cfg(test)]
mod p3b_tests;
#[cfg(test)]
mod p5_tests;

use dsv4_core::{EngineConfig, EngineError, MetricsRegistry, ModelConfig, Result};
use dsv4_loader::ChatTokenizer;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::mpsc;

pub use arena::{
    ArenaDims, AttentionBuffers, BackboneBuffers, DrafterBuffers, HeadBuffers, MoeBuffers,
    ScratchArena, StepInputBuffers, DEFAULT_LM_HEAD_MAX_ROWS, MARKOV_REDUCE_SLOT_BYTES,
};
pub use cuda_graph::{CudaGraphOps, CudaGraphRunner, ExecutionMode, GraphKind, GraphRunnerStats};
pub use drafter::{
    allocate_edgeagent_draft_widths, build_verify_padding_mask, combine_tp_markov_reduce,
    extract_prompt_logprobs_pos, extract_top_logprobs, fused_markov_step_reduce,
    parse_confgate_coef, parse_confgate_costs, record_spec_decode_metrics, rejection_sample_greedy,
    rejection_sample_stochastic, select_verify_graph_bucket, softmax_with_temperature_and_log_q_max,
    ConfGateConfig, ConfGateMode, DraftStepReport, DsparkDrafter, MarkovShardReduce,
    MarkovStepReduce, RejectionResult, StepRng, DEFAULT_DSV4_GRAPH_BUCKETS,
    DEFAULT_DSV4_MULTI_ROW_SCALE, DEFAULT_DSV4_PAD_ROW_FRAC, DEFAULT_DSV4_RX_CLIFF_MS,
    DEFAULT_V4_FLASH_COEF, DEFAULT_V4_FLASH_TP2_COST_MS,
};
pub use dsv4_cuda::{
    PmQosGuard, PmQosStatus, DEFAULT_PM_QOS_US, PM_QOS_DEVICE_PATH, PM_QOS_ENV_VAR,
};
pub use kv_cache::{
    chain_block_hash, salt_root_hash, BlockHash, BlockId, CircularBufferSpec, CircularBufferState,
    KvCacheManager, KvCacheStats, KvCowBlockCopy, KvPoolGeometry, KvSourceLayerGeometry,
    SeqKvState, MIN_CIRCULAR_BUFFER_STATES,
};
pub use live::{
    advise_dontneed_model_dir, boot_live_engine, effective_free_kv_bytes,
    linux_proc_meminfo_bytes, offset_rendezvous_port, parse_green_ctx_sms_env,
    parse_green_ctx_sms_str, parse_proc_meminfo_bytes, resolve_boot_num_spec_tokens,
    resolve_boot_num_spec_tokens_with_draft, LiveBootSummary, LiveEngineOptions, RealCudaGraphOps,
    DEFAULT_ADAPTIVE_DRAFT_TOKENS, DEFAULT_GREEN_CTX_SMS, DEFAULT_MAX_VERIFY_ROWS,
    GREEN_CTX_SMS_ENV_VAR, MAX_ADAPTIVE_DRAFT_TOKENS, MAX_V4_ADAPTIVE_DRAFT_TOKENS,
};
pub use mock::{
    build_mock_runtime, sample_v4_flash_model_config, MockAttentionKernels, MockComm,
    MockCudaGraphOps, MockExl3Kernels, MockLogitsModel, MockTokenizer,
};
pub use pipeline::{
    apply_union_top5_ua2, profile_timing_enabled, Dsv4Pipeline, ForwardStepInput,
    ForwardStepReport, LmHeadMode, LM_HEAD_AG_CHUNK_ROWS,
};
pub use runtime::{
    DraftProposal, Dsv4Engine, Dsv4Runtime, EngineStepSummary, FilteredPiece,
    IncrementalTokenDecoder, LiveGpuBridge, LogitsBackend, RawEncoderFn, ThinkingFilter,
    UnusedLogitsBackend, CONFGATE_LOG_ENV_VAR,
};
pub use scheduler::{
    Scheduler, SchedulerConfig, SchedulerStats, SequenceState, DEFAULT_DECODE_YIELD_CHUNK_SIZE,
    DEFAULT_PREFILL_CHUNK_SIZE,
};
pub use swa_cache::{
    compute_swa_page_cache_capacity, parse_swa_page_cache_mb_env, parse_swa_page_cache_mb_str,
    verify_swa_page_chain, SwaCopyOps, SwaPageCache, SwaPageCacheStats, DEFAULT_SWA_PAGE_CACHE_MB,
    SWA_PAGE_CACHE_ENV_VAR,
};
pub use tp::{
    DraftSeqInput, InMemoryTpChannel, InMemoryTpHub, LocalTpChannel, StepKind, StepPlan,
    StepSeqEntry, SwaPageCapture, TcpRendezvousChannel, TpControlChannel, MAX_TP_FRAME_BYTES,
    TP_FRAME_MAGIC,
};
pub use weights::{
    BackboneLayerWeights, CompressorWeights, DrafterLayerWeights, DrafterWeights,
    Fp8Block128BatchedView, Fp8Block128View, HcHeadWeights, IndexerWeights, LinearWeight,
    MhcWeights, ModelWeights, SharedExpertDenseWeights, WfmtE2m3BatchedView, WfmtE2m3View,
};

/// Generates a non-repeating per-request seed via an atomic counter mixed with wall-clock time
/// (`splitmix64`) so unseeded `temperature > 0` requests produce distinct stochastic samples.
pub fn next_random_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sampling and output options normalized from `/v1/chat/completions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub request_id: String,
    pub prompt_tokens: Vec<u32>,
    #[serde(default)]
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
    pub enable_thinking: bool,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub prompt_logprobs: Option<usize>,
    pub return_tokens_as_token_ids: bool,
    pub return_token_ids: bool,
    #[serde(default)]
    pub cache_salt: Option<String>,
    /// Optional shared-prefix junction token offsets (e.g. system prompt / prior turn boundaries)
    /// where SWA KV pages are snapshotted so subsequent requests sharing the prefix achieve instant
    /// prefix-cache hits.
    #[serde(default)]
    pub prefix_junction_anchors: Vec<usize>,
}

impl Default for GenerateRequest {
    fn default() -> Self {
        Self {
            request_id: String::new(),
            prompt_tokens: Vec::new(),
            min_tokens: 0,
            max_tokens: 256,
            temperature: 0.0,
            seed: None,
            ignore_eos: false,
            enable_thinking: false,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: None,
            return_tokens_as_token_ids: false,
            return_token_ids: false,
            cache_salt: None,
            prefix_junction_anchors: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogprobEntry {
    pub token_id: u32,
    pub token_text: String,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptLogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
    pub rank: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenDelta {
    pub token_id: u32,
    pub text: String,
    pub is_thinking: bool,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    #[serde(default)]
    pub logprob: Option<f32>,
    pub top_logprobs: Vec<TopLogprobEntry>,
    #[serde(default)]
    pub prompt_logprobs: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
}

/// Runtime facade wrapping target forward, DSpark MTP + DepthGate, paged 262K KV/prefix cache,
/// CUDA graph replay, and continuous batching scheduler.
pub trait InferenceRuntime: Send + Sync {
    fn model_config(&self) -> &ModelConfig;
    fn engine_config(&self) -> &EngineConfig;
    fn metrics(&self) -> &Arc<MetricsRegistry>;
    fn submit(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<Result<TokenDelta>>>;

    fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
        None
    }

    fn encode_raw(&self, _text: &str, _add_special_tokens: bool) -> Result<Vec<u32>> {
        Err(EngineError::Unimplemented("InferenceRuntime::encode_raw"))
    }

    fn max_logprobs(&self) -> usize {
        64
    }

    fn is_ready(&self) -> bool {
        true
    }
}

pub fn stub_unimplemented() -> EngineError {
    EngineError::Unimplemented("dsv4-model")
}
