// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::error::{EngineError, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Supported element dtypes across weights, activations, KV caches, and RoCE collectives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    Bf16,
    F16,
    F32,
    I8,
    I16,
    I32,
    I64,
    U8,
    F8E4M3,
    F8E8M0,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::F8E4M3 | Self::F8E8M0 => 1,
            Self::Bf16 | Self::F16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    /// Parses safetensors dtype tags into `DType`.
    pub fn from_safetensors_tag(tag: &str) -> Result<Self> {
        match tag {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "I8" => Ok(Self::I8),
            "I16" => Ok(Self::I16),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "U8" => Ok(Self::U8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E8M0" => Ok(Self::F8E8M0),
            other => Err(EngineError::TensorMismatch {
                tensor: "<safetensors>".to_owned(),
                reason: format!("unsupported dtype tag {other:?}"),
            }),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Bf16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E8M0 => "F8_E8M0",
        };
        f.write_str(s)
    }
}

/// Logical metadata for a dense contiguous or strided tensor buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorDesc {
    pub fn numel(&self) -> Result<usize> {
        self.shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| EngineError::TensorMismatch {
                tensor: self.name.clone(),
                reason: "element count overflow".to_owned(),
            })
        })
    }

    pub fn nbytes(&self) -> Result<usize> {
        let elems = self.numel()?;
        elems
            .checked_mul(self.dtype.byte_size())
            .ok_or_else(|| EngineError::TensorMismatch {
                tensor: self.name.clone(),
                reason: "byte size overflow".to_owned(),
            })
    }
}

/// Opaque typed device pointer passed across crate/FFI boundaries without leaking CUDA headers.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DevicePtr(pub u64);

impl DevicePtr {
    pub const NULL: Self = Self(0);

    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    pub const fn offset_bytes(self, bytes: usize) -> Self {
        Self(self.0 + bytes as u64)
    }
}

/// SM121 KV cache byte geometry constants for DeepSeek V4 Flash.
pub const SWA_KV_BYTES_PER_TOKEN: usize = 512 + 16; // 512 FP8 E4M3 + 16 UE8M0 scales
pub const SWA_PAGE_TOKENS: usize = 64;
pub const INDEXER_K_BYTES_PER_ROW: usize = 128 + 4; // 128 FP8 E4M3 + 4 FP32 scale

/// Default CUDA-graph row buckets `[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]`.
/// Exact odd buckets `3, 5, 7` eliminate padded-row overhead on `cap in {2, 4, 6}` inside `RX=8`.
pub const DEFAULT_DECODE_GRAPH_SIZES: &[usize] = &[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24];
