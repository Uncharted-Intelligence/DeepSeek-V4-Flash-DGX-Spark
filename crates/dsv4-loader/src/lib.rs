// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

pub mod config_loader;
pub mod io_direct;
pub mod npz;
pub mod safetensors;
pub mod tokenizer;
pub mod weights;
pub mod woa_qdq;

use dsv4_core::{DType, EngineError, Exl3MoePlan, ModelConfig, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub use config_loader::{
    load_and_validate_exl3_plan, load_extended_config, load_model_config,
    parse_extended_config_str, parse_model_config_str, Dsv4ExtendedConfig,
};
pub use io_direct::{
    advise_madv_dontneed, drop_file_page_cache, env_direct_io_enabled, env_double_buffer_bytes,
    env_double_buffer_enabled, AlignedBuffer, DirectReadFile, DoubleBufferedDirectReader,
    DEFAULT_BOUNCE_BYTES, DEFAULT_DOUBLE_BUFFER_BYTES, DIRECT_ALIGN, DOUBLE_BUFFER_MIN_READ_BYTES,
    MAX_DOUBLE_BUFFER_BYTES,
};
pub use npz::{load_npz_f64, parse_npy_f64, ConfFeatHead, NpyArrayF64};
pub use safetensors::{
    parse_safetensors_header, read_tensor_bytes_from_file, CheckpointIndex, SafetensorsEntry,
    SafetensorsHeader, INDEX_FILENAME, MAX_SAFETENSORS_HEADER_BYTES, SINGLE_SHARD_FILENAME,
};
pub use tokenizer::{
    parse_dsv4_completion, render_dsv4_chat_prompt, render_dsv4_chat_prompt_from_json,
    ChatFormatOptions, Dsv4ChatTokenizer, ParsedCompletion, ReasoningEffort, ASSISTANT_SP_TOKEN,
    BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, IMAGE_PLACEHOLDER, LATEST_REMINDER_SP_TOKEN, PAD_TOKEN,
    REASONING_EFFORT_HIGH, REASONING_EFFORT_MAX, SYSTEM_SP_TOKEN, THINKING_END_TOKEN,
    THINKING_START_TOKEN, TOOL_CALLS_BLOCK_NAME, TOOL_CALL_TAG_NAME, TOOL_PARAMETER_TAG_NAME,
    USER_SP_TOKEN,
};
pub use weights::{
    drafter_main_proj_shard_mode, expand_and_swizzle_mxfp8_2d_scales_to_128x4,
    fp8_e8m0_to_marlin_bf16, quantize_bf16_to_fp8_block128, quantize_fp8_to_e2m1rel32,
    quantize_fp8_to_e2m2rel32, quantize_fp8_to_e2m3rel32, repack_e2m3_chunked, repack_fp8_chunked,
    resolve_effective_mtp_layers, swizzle_mxfp8_scales_1d_to_128x4, unswizzle_mxfp8_128x4_scales,
    Dsv4MtpLayerWeights, FileWeightLoader, Fp8Block128Weight, HostDenseLinear, HostTensor,
    MtpDrafterWeights, Mxfp8ShardMode, Mxfp8Weight, RoutedMoeBank, SwizzledMxfp8Scales,
    WfmtE2m3Weight, WfmtOverlay, BLACKWELL_SF_TILE_K, BLACKWELL_SF_TILE_M,
};
pub use woa_qdq::{
    dequant_mxfp8_row_to_f32, f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32,
    quantize_bf16_rows_to_fp8_e4m3fn, quantize_bf16_rows_to_int4_sym, ue8m0_to_f32,
    FP8_E4M3FN_MAX,
};

/// Byte offset and shape metadata for one tensor inside a safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorLocation {
    pub file: PathBuf,
    pub data_offset: u64,
    pub byte_len: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// DeepSeek V4 Flash tokenizer + chat template encoder (`tokenizer.json`).
pub trait ChatTokenizer: Send + Sync {
    fn encode_chat(
        &self,
        messages_json: &[serde_json::Value],
        enable_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>>;

    fn encode_chat_with_effort(
        &self,
        messages_json: &[serde_json::Value],
        enable_thinking: bool,
        _reasoning_effort: Option<ReasoningEffort>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>> {
        self.encode_chat(messages_json, enable_thinking, add_generation_prompt)
    }

    fn decode_tokens(&self, tokens: &[u32]) -> Result<String>;

    /// Decodes token IDs while preserving special tokens (e.g. `<think>` / `</think>`),
    /// allowing streaming callers (`ThinkingFilter`) to observe closing `</think>` tags that
    /// `decode_tokens` (`skip_special_tokens = true`) strips.
    fn decode_tokens_with_specials(&self, tokens: &[u32]) -> Result<String> {
        self.decode_tokens(tokens)
    }

    fn think_start_token_id(&self) -> Option<u32> {
        None
    }

    fn think_end_token_id(&self) -> Option<u32> {
        None
    }

    /// Encodes raw text without applying any chat template (for `/tokenize` and `/v1/completions`).
    fn encode_raw(&self, _text: &str, _add_special_tokens: bool) -> Result<Vec<u32>> {
        Err(EngineError::Unimplemented("ChatTokenizer::encode_raw"))
    }

    fn vocab_size(&self) -> usize;

    fn eos_token_id(&self) -> u32;
}

/// Loads `ModelConfig`, `Exl3MoePlan`, shard indices, and TP-sharded weights (`O_DIRECT` + `MADV_DONTNEED`).
pub trait WeightLoader: Send + Sync {
    fn load_config(&self, model_dir: &Path) -> Result<ModelConfig>;
    fn load_exl3_plan(&self, model_dir: &Path, cfg: &ModelConfig) -> Result<Exl3MoePlan>;
}
