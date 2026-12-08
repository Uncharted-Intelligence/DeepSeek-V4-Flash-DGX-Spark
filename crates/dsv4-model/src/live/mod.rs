// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Live GPU runtime wiring for DeepSeek V4 Flash (`dsv4-model`).
//!
//! Connects real `dsv4-loader` safetensors checkpoints (`O_DIRECT` + `MADV_DONTNEED`),
//! `dsv4-cuda` streams/events/CUDA Graphs/Green Contexts, `dsv4-exl3` SM121 wgemm+MoE+mHC kernels,
//! `dsv4-attn` SWA/compressor/FP8-indexer/4-split-MLA kernels, and `dsv4-comm` dual-rail
//! `RoceOneshotComm` / `NoopComm` directly into `Dsv4Pipeline`, `DsparkDrafter`, `Scheduler`,
//! and `Dsv4Engine`.
//!
//! Explicit byte-budgeted KV allocation via `dsv4_cuda::mem_info()` enforces `>= kv_headroom_gib`
//! free unified RAM on GB10 so `pswpin == 0`.

mod attn_kernels;
mod boot;
mod bridge;
mod config;
mod control_slab;
mod cuda_ops;
mod exl3_kernels;
mod gpu_memory;
mod profiler;
mod weights_load;

pub use boot::boot_live_engine;
pub use config::{
    advise_dontneed_model_dir, effective_free_kv_bytes, linux_proc_meminfo_bytes,
    offset_rendezvous_port, parse_green_ctx_sms_env, parse_green_ctx_sms_str,
    parse_proc_meminfo_bytes, resolve_boot_num_spec_tokens, resolve_boot_num_spec_tokens_with_draft,
    LiveBootSummary, LiveEngineOptions, DEFAULT_ADAPTIVE_DRAFT_TOKENS, DEFAULT_GREEN_CTX_SMS,
    DEFAULT_MAX_VERIFY_ROWS, GREEN_CTX_SMS_ENV_VAR, INDEXER_PREFILL_SCRATCH_MAX_SEQ,
    MAX_ADAPTIVE_DRAFT_TOKENS, MAX_V4_ADAPTIVE_DRAFT_TOKENS,
};
pub use cuda_ops::RealCudaGraphOps;
#[cfg(test)]
pub(crate) use control_slab::{
    diff_block_table_range, diff_swa_block_table_range, PinnedControlSlab,
};
