// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use thiserror::Error;

/// Unified error type across the `dsv4` engine crates.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid configuration for {field}: {reason}")]
    Config { field: String, reason: String },

    #[error("missing required configuration field: {field}")]
    MissingField { field: String },

    #[error("invalid EXL3 MoE plan: {0}")]
    Plan(String),

    #[error("unsupported tensor-parallel topology tp_size={tp_size}, tp_rank={tp_rank}: {reason}")]
    Topology {
        tp_size: usize,
        tp_rank: usize,
        reason: String,
    },

    #[error("shape or dtype mismatch for {tensor}: {reason}")]
    TensorMismatch { tensor: String, reason: String },

    #[error("CUDA runtime/driver failure in {op}: code={code} ({message})")]
    Cuda {
        op: String,
        code: i32,
        message: String,
    },

    #[error("RDMA/RoCE communication failure in {op}: {reason}")]
    Comm { op: String, reason: String },

    #[error("checkpoint/safetensors I/O failure for {path}: {reason}")]
    Io { path: String, reason: String },

    #[error("scheduler/runtime capacity exceeded: {0}")]
    Capacity(String),

    #[error("unimplemented component {0}")]
    Unimplemented(&'static str),
}

pub type Result<T> = std::result::Result<T, EngineError>;
