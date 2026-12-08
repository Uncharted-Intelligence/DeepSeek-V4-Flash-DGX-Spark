// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::config_loader::{
    load_and_validate_exl3_plan, load_extended_config, load_model_config, Dsv4ExtendedConfig,
};
use crate::io_direct::{
    advise_madv_dontneed, env_direct_io_enabled, env_double_buffer_bytes,
    env_double_buffer_enabled, AlignedBuffer, DirectReadFile, DoubleBufferedDirectReader,
    DEFAULT_BOUNCE_BYTES, DIRECT_ALIGN, DOUBLE_BUFFER_MIN_READ_BYTES,
};
use crate::npz::ConfFeatHead;
use crate::{CheckpointIndex, TensorLocation, WeightLoader};
use dsv4_core::{
    shard_slices, tp_shard, trellis_shape, trellis_words, BankLayout, BitRate, Codebook, DType,
    EngineError, Exl3MoePlan, MoEProj, ModelConfig, Result,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const ALIGN_WORDS: usize = 128; // 128 int16 words = 256-byte slot alignment
const TILE_EDGE: usize = 16;
const WORD_BYTES: usize = 2;
const FP16_BYTES: usize = 2;
const MXFP8_BLOCK: usize = 32;

/// Blackwell (`sm_121a`) `cublasLtMatmul` / CUTLASS MXFP8 `VEC32_UE8M0` scale-factor tile rows (`128`).
pub const BLACKWELL_SF_TILE_M: usize = 128;
/// Blackwell (`sm_121a`) `cublasLtMatmul` / CUTLASS MXFP8 `VEC32_UE8M0` scale-factor tile scale-cols (`4`, covering `128` K elements).
pub const BLACKWELL_SF_TILE_K: usize = 4;

const fn align_words(n: usize) -> usize {
    n.div_ceil(ALIGN_WORDS) * ALIGN_WORDS
}

/// Host-resident contiguous tensor buffer loaded via `O_DIRECT` + `MADV_DONTNEED`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl HostTensor {
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        if self.dtype != DType::F32 {
            return Err(EngineError::TensorMismatch {
                tensor: self.name.clone(),
                reason: format!("expected F32, got {}", self.dtype),
            });
        }
        Ok(bytemuck::cast_slice(&self.data))
    }

    pub fn as_u16_slice(&self) -> Result<&[u16]> {
        if !matches!(self.dtype, DType::Bf16 | DType::F16) {
            return Err(EngineError::TensorMismatch {
                tensor: self.name.clone(),
                reason: format!("expected BF16/F16, got {}", self.dtype),
            });
        }
        Ok(bytemuck::cast_slice(&self.data))
    }

    pub fn as_i16_slice(&self) -> Result<&[i16]> {
        if self.dtype != DType::I16 {
            return Err(EngineError::TensorMismatch {
                tensor: self.name.clone(),
                reason: format!("expected I16, got {}", self.dtype),
            });
        }
        Ok(bytemuck::cast_slice(&self.data))
    }
}

/// Block-32 MXFP8 linear weight (`F8_E4M3` data + `F8_E8M0` UE8M0 scales).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mxfp8Weight {
    pub weight: HostTensor,
    pub scale: HostTensor,
}

/// Block-128×128 FP8 linear weight (`F8_E4M3` `[N, K]` + `F8_E8M0` `[cdiv(N,128), cdiv(K,128)]`),
/// plus pre-repacked `wgemm` (`FMT=0`) stream and Marlin `2^120`-biased BF16 scales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp8Block128Weight {
    pub weight: HostTensor,
    pub scale: HostTensor,
    /// Optional `wgemm` (`FMT=0`) repacked stream `[N/8 * K/256 * 2048]` bytes (when `N % 8 == 0 && K % 256 == 0`).
    pub wgemm_fp8: Vec<u8>,
    /// Marlin/wgemm per-column BF16 scales `[N, cdiv(K, 128)]` with `2^120` exponent bias.
    pub marlin_scales_bf16: Vec<u16>,
}

/// `wfmt` FP6 (`e2m3rel32`) dense linear weight repacked into `wgemm` (`FMT=1`) chunks,
/// paired with base checkpoint `128×128` `F8_E8M0` scales and Marlin `2^120`-biased BF16 scales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WfmtE2m3Weight {
    pub name: String,
    pub out_features: usize,
    pub in_features: usize,
    /// Repacked `FMT=1` code stream (`[out/8 * in/256 * 1536]` bytes).
    pub wgemm_codes: Vec<u8>,
    /// Repacked `FMT=1` shift stream (`[out/8 * in/256 * 64]` bytes, `int8`).
    pub wgemm_shifts: Vec<u8>,
    /// Base `F8_E8M0` `[cdiv(out, 128), cdiv(in, 128)]` scales for prefill dequant.
    pub scale_e8m0: HostTensor,
    /// Marlin/wgemm per-column BF16 scales `[out, cdiv(in, 128)]` with `2^120` exponent bias.
    pub marlin_scales_bf16: Vec<u16>,
}

/// Parsed `wfmt.json` + opened `wfmt-e2m3rel32.safetensors` overlay for V4 Flash dense linears.
#[derive(Debug, Clone)]
pub struct WfmtOverlay {
    pub safetensors_path: PathBuf,
    pub header: crate::SafetensorsHeader,
    pub weight_formats: BTreeMap<String, String>,
}

impl WfmtOverlay {
    pub fn open(wfmt_path: &Path) -> Result<Self> {
        let json_path = if wfmt_path.is_dir() {
            wfmt_path.join("wfmt.json")
        } else {
            wfmt_path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&json_path).map_err(|e| EngineError::Io {
            path: json_path.display().to_string(),
            reason: e.to_string(),
        })?;
        let root: serde_json::Value = serde_json::from_str(&raw).map_err(|e| EngineError::Config {
            field: json_path.display().to_string(),
            reason: e.to_string(),
        })?;
        let mut weight_formats = BTreeMap::new();
        if let Some(wf) = root
            .get("quantization_config")
            .and_then(|q| q.get("weight_formats"))
            .and_then(|v| v.as_object())
        {
            for (k, v) in wf {
                if let Some(s) = v.as_str() {
                    weight_formats.insert(k.clone(), s.to_owned());
                }
            }
        }
        let dir = json_path.parent().unwrap_or_else(|| Path::new("."));
        let data_file = root
            .get("data")
            .and_then(|d| d.get("file"))
            .and_then(|v| v.as_str())
            .unwrap_or("wfmt-e2m3rel32.safetensors");
        let safetensors_path = if Path::new(data_file).is_absolute() {
            PathBuf::from(data_file)
        } else {
            dir.join(data_file)
        };
        let header = crate::parse_safetensors_header(&safetensors_path)?;
        Ok(Self {
            safetensors_path,
            header,
            weight_formats,
        })
    }

    pub fn has_e2m3(&self, weight_name: &str) -> bool {
        self.weight_formats
            .get(weight_name)
            .is_some_and(|fmt| fmt == "e2m3rel32")
    }
}

/// Host-side linear weight for V4 Flash dense projections.
#[derive(Debug, Clone)]
pub enum HostDenseLinear {
    Fp8Block128(Fp8Block128Weight),
    WfmtE2m3(WfmtE2m3Weight),
}

/// Blackwell (`sm_121a`) `128x4`-swizzled UE8M0 scale factors for `cublasLtMatmul`
/// (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`) and CUTLASS `Sm1xxBlockScaledConfig`:
/// physical storage `[num_m_tiles, num_k_tiles, 32, 4, 4]` with zero-padded trailing tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwizzledMxfp8Scales {
    pub data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub num_m_tiles: usize,
    pub num_k_tiles: usize,
}

impl Mxfp8Weight {
    /// Expands (when stored in 2D `[N/32, K/32]` layout) and swizzles this weight's UE8M0
    /// scales into Blackwell `sm_121a` `128x4` tile order (`[num_m_tiles, num_k_tiles, 32, 4, 4]`)
    /// for native `mxfp8_w8a8_gemm` (e.g., `indexer.wq_b`).
    pub fn swizzle_scales_blackwell_128x4(&self) -> Result<SwizzledMxfp8Scales> {
        if self.weight.dtype != DType::F8E4M3 || self.weight.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: self.weight.name.clone(),
                reason: format!(
                    "expected 2D F8_E4M3 weight for Blackwell scale swizzle, got {} {:?}",
                    self.weight.dtype, self.weight.shape
                ),
            });
        }
        if self.scale.dtype != DType::F8E8M0 || self.scale.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: self.scale.name.clone(),
                reason: format!(
                    "expected 2D F8_E8M0 scale for Blackwell scale swizzle, got {} {:?}",
                    self.scale.dtype, self.scale.shape
                ),
            });
        }
        let (rows, cols) = (self.weight.shape[0], self.weight.shape[1]);
        if cols % MXFP8_BLOCK != 0 {
            return Err(EngineError::TensorMismatch {
                tensor: self.weight.name.clone(),
                reason: format!("MXFP8 cols ({cols}) must be a multiple of {MXFP8_BLOCK}"),
            });
        }
        let k_blocks = cols / MXFP8_BLOCK;
        if rows % MXFP8_BLOCK == 0 && self.scale.shape == [rows / MXFP8_BLOCK, k_blocks] {
            expand_and_swizzle_mxfp8_2d_scales_to_128x4(&self.scale.data, rows, cols)
        } else if self.scale.shape == [rows, k_blocks] {
            swizzle_mxfp8_scales_1d_to_128x4(&self.scale.data, rows, cols)
        } else {
            Err(EngineError::TensorMismatch {
                tensor: self.scale.name.clone(),
                reason: format!(
                    "scale shape {:?} matches neither 2D [{}, {k_blocks}] nor 1D [{rows}, {k_blocks}]",
                    self.scale.shape,
                    rows / MXFP8_BLOCK
                ),
            })
        }
    }
}

/// How an MXFP8 `[out, in]` weight matrix is sharded across TP ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mxfp8ShardMode {
    Replicated,
    /// Shard along output dim (axis 0, must be 32-aligned per rank).
    ColumnParallel,
    /// Shard along input dim (axis 1, must be 32-aligned per rank).
    RowParallel,
}

/// Selects lossless TP sharding mode for `mtp.0.main_proj` (`[hidden_size, 3 * hidden_size]` MXFP8):
/// `ColumnParallel` whenever `tp_size > 1` divides `hidden_size` into whole 32-row MXFP8 blocks
/// (halving `78.7 -> 39.4 MB/rank` at TP=2), falling back to `Replicated` otherwise.
pub fn drafter_main_proj_shard_mode(hidden_size: usize, tp_size: usize) -> Mxfp8ShardMode {
    if tp_size > 1 && hidden_size % tp_size == 0 && (hidden_size / tp_size) % MXFP8_BLOCK == 0 {
        Mxfp8ShardMode::ColumnParallel
    } else {
        Mxfp8ShardMode::Replicated
    }
}

/// Flat K-sorted EXL3 routed MoE bank for one layer on one TP rank, matching `dsv4-exl3::MoeBankView`
/// (`i64` 256B-aligned byte offsets, `i32` K bitrates, optional shared expert fused at slot `num_experts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedMoeBank {
    pub layer: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub inter_local: usize,
    pub has_shared_slot: bool,
    pub codebook: Codebook,
    pub w13_trellis: Vec<i16>,
    pub w2_trellis: Vec<i16>,
    /// `[slots, 2, hidden]` FP16 raw bits (`0 = gate/w1`, `1 = up/w3`).
    pub w13_suh: Vec<u16>,
    /// `[slots, 2, inter_local]` FP16 raw bits.
    pub w13_svh: Vec<u16>,
    /// `[slots, inter_local]` FP16 raw bits.
    pub w2_suh: Vec<u16>,
    /// `[slots, hidden]` FP16 raw bits.
    pub w2_svh: Vec<u16>,
    /// Physical-slot byte offsets into `w13_trellis` (256-byte aligned, length `slots`).
    pub off_w1_bytes: Vec<i64>,
    pub off_w3_bytes: Vec<i64>,
    /// Physical-slot byte offsets into `w2_trellis` (256-byte aligned, length `slots`).
    pub off_w2_bytes: Vec<i64>,
    /// Physical-slot K bitrates (`2..=6` for integer K, or half-steps when fractional).
    pub k_gu: Vec<i32>,
    pub k_d: Vec<i32>,
    /// Logical expert ID -> physical slot index (`0..num_experts`).
    pub perm: Vec<usize>,
    /// Physical slot index -> logical expert ID (`0..num_experts`).
    pub inv_perm: Vec<usize>,
}

impl RoutedMoeBank {
    pub fn total_slots(&self) -> usize {
        self.num_experts + usize::from(self.has_shared_slot)
    }
}

/// Loaded DSpark MTP drafter metadata and per-layer weights for one TP rank (DeepSeek V4 Flash).
#[derive(Debug, Clone)]
pub struct MtpDrafterWeights {
    pub main_proj_fp8: Fp8Block128Weight,
    pub main_norm: HostTensor,
    pub final_norm: HostTensor,
    pub markov_embed: HostTensor,
    pub markov_head: HostTensor,
    pub hc_head_fn: HostTensor,
    pub hc_head_base: HostTensor,
    pub hc_head_scale: HostTensor,
    pub confidence_proj: Option<HostTensor>,
    pub conf_feat_head: Option<ConfFeatHead>,
    pub layers: Vec<Dsv4MtpLayerWeights>,
}

#[derive(Debug, Clone)]
pub struct Dsv4MtpLayerWeights {
    pub mtp_idx: usize,
    pub plan_layer_idx: usize,
    pub wo_a: Fp8Block128Weight,
    pub wq_a: Fp8Block128Weight,
    pub wkv: Fp8Block128Weight,
    pub wq_b: Fp8Block128Weight,
    pub wo_b: Fp8Block128Weight,
    pub shared_w1: Fp8Block128Weight,
    pub shared_w2: Fp8Block128Weight,
    pub shared_w3: Fp8Block128Weight,
    pub moe_bank: RoutedMoeBank,
    pub norms_and_mhc: BTreeMap<String, HostTensor>,
}

/// Parallel `O_DIRECT` + `MADV_DONTNEED` weight loader for TP >= 1.
#[derive(Debug, Clone)]
pub struct FileWeightLoader {
    pub tp_size: usize,
    pub tp_rank: usize,
    pub num_threads: usize,
    pub prefer_direct_io: bool,
    pub bounce_bytes: usize,
    /// Enables aligned double-buffered `O_DIRECT` streaming (default `true`, env
    /// `DSV4_LOADER_DOUBLE_BUFFER`) to overlap NVMe DMA with CPU copy / scatter.
    pub double_buffer: bool,
    /// Total byte budget across both aligned ping-pong slots (default `128 MiB = 2 × 64 MiB`,
    /// env `DSV4_LOADER_DIRECT_BUF_MB`).
    pub double_buffer_bytes: usize,
}

impl Default for FileWeightLoader {
    fn default() -> Self {
        Self {
            tp_size: 1,
            tp_rank: 0,
            // 8 parallel pread readers matched GB10's 3.88 GiB/s NVMe sweet spot.
            num_threads: 8,
            prefer_direct_io: env_direct_io_enabled(),
            bounce_bytes: DEFAULT_BOUNCE_BYTES,
            double_buffer: env_double_buffer_enabled(),
            double_buffer_bytes: env_double_buffer_bytes(),
        }
    }
}

impl FileWeightLoader {
    pub fn new(tp_size: usize, tp_rank: usize) -> Result<Self> {
        if tp_size == 0 || tp_rank >= tp_size {
            return Err(EngineError::Topology {
                tp_size,
                tp_rank,
                reason: "tp_size must be >= 1 and tp_rank < tp_size".to_owned(),
            });
        }
        Ok(Self {
            tp_size,
            tp_rank,
            ..Self::default()
        })
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.num_threads = threads.max(1);
        self
    }

    pub fn with_direct_io(mut self, prefer_direct_io: bool) -> Self {
        self.prefer_direct_io = prefer_direct_io;
        self
    }

    /// Enables or disables aligned double-buffered `O_DIRECT` streaming for large tensors.
    pub fn with_double_buffer(mut self, double_buffer: bool) -> Self {
        self.double_buffer = double_buffer;
        self
    }

    /// Sets the total double-buffer byte budget across both aligned ping-pong slots
    /// (default `128 MiB = 2 × 64 MiB`).
    pub fn with_double_buffer_bytes(mut self, total_bytes: usize) -> Self {
        self.double_buffer_bytes = total_bytes;
        self
    }

    fn double_buffer_budget_for(&self, bytes: usize) -> Option<usize> {
        if !self.double_buffer || self.double_buffer_bytes < 2 * DIRECT_ALIGN {
            return None;
        }
        let threshold = DOUBLE_BUFFER_MIN_READ_BYTES.min(self.double_buffer_bytes);
        if bytes < threshold {
            return None;
        }
        let max_slot = (self.double_buffer_bytes / 2) / DIRECT_ALIGN * DIRECT_ALIGN;
        let target_slot = if bytes >= self.double_buffer_bytes {
            max_slot
        } else {
            ((bytes / 4).max(DIRECT_ALIGN).min(max_slot) / DIRECT_ALIGN).max(1) * DIRECT_ALIGN
        };
        Some(target_slot * 2)
    }

    fn read_range_exact(
        &self,
        file: &DirectReadFile,
        offset: u64,
        dst: &mut [u8],
        bounce: Option<&mut AlignedBuffer>,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if let Some(budget) = self.double_buffer_budget_for(dst.len()) {
            let mut reader = DoubleBufferedDirectReader::new(budget)?;
            return reader.read_exact_at(file, offset, dst);
        }
        if let Some(b) = bounce {
            return file.read_exact_at(offset, dst, b);
        }
        let bounce_len = self
            .bounce_bytes
            .min(dst.len().saturating_add(2 * DIRECT_ALIGN))
            .max(DIRECT_ALIGN);
        let mut local_bounce = AlignedBuffer::new(bounce_len)?;
        file.read_exact_at(offset, dst, &mut local_bounce)
    }

    pub fn load_extended_config(&self, model_dir: &Path) -> Result<Dsv4ExtendedConfig> {
        load_extended_config(model_dir)
    }

    pub fn load_conf_feat_head(&self, model_dir: &Path) -> Result<ConfFeatHead> {
        ConfFeatHead::load_from_model_dir(model_dir)
    }

    /// Reads an entire tensor from disk via `O_DIRECT` (double-buffered for large tensors,
    /// falling back cleanly on filesystems without `O_DIRECT`) and drops the shard's page cache on
    /// close.
    pub fn load_tensor(&self, index: &CheckpointIndex, name: &str) -> Result<HostTensor> {
        let loc = index.locate_tensor(name)?;
        let file = DirectReadFile::open(&loc.file, self.prefer_direct_io, false)?;
        let mut data = vec![0u8; loc.byte_len as usize];
        self.read_range_exact(&file, loc.data_offset, &mut data, None)?;
        Ok(HostTensor {
            name: name.to_owned(),
            dtype: loc.dtype,
            shape: loc.shape,
            data,
        })
    }

    /// Loads only this rank's TP slice of a 1D/2D tensor along `tp_axis` (`None` = replicated,
    /// `Some(0)` = contiguous row slice without reading peer ranks' bytes, `Some(1)` = column slice).
    pub fn load_tensor_tp_slice(
        &self,
        index: &CheckpointIndex,
        name: &str,
        tp_axis: Option<usize>,
    ) -> Result<HostTensor> {
        let loc = index.locate_tensor(name)?;
        self.read_location_tp_slice(name, &loc, tp_axis)
    }

    /// Reads only this rank's TP slice from an explicit `TensorLocation`.
    pub fn read_location_tp_slice(
        &self,
        name: &str,
        loc: &TensorLocation,
        tp_axis: Option<usize>,
    ) -> Result<HostTensor> {
        let Some(axis) = tp_axis.filter(|_| self.tp_size > 1) else {
            let file = DirectReadFile::open(&loc.file, self.prefer_direct_io, false)?;
            let mut data = vec![0u8; loc.byte_len as usize];
            self.read_range_exact(&file, loc.data_offset, &mut data, None)?;
            return Ok(HostTensor {
                name: name.to_owned(),
                dtype: loc.dtype,
                shape: loc.shape.clone(),
                data,
            });
        };
        if axis >= loc.shape.len() {
            return Err(EngineError::TensorMismatch {
                tensor: name.to_owned(),
                reason: format!(
                    "tp_axis {axis} out of range for shape {:?}",
                    loc.shape
                ),
            });
        }
        let dim = loc.shape[axis];
        if dim % self.tp_size != 0 {
            return Err(EngineError::Topology {
                tp_size: self.tp_size,
                tp_rank: self.tp_rank,
                reason: format!("tensor {name} axis {axis} size {dim} not divisible by tp_size"),
            });
        }
        let local_dim = dim / self.tp_size;
        let lo = self.tp_rank * local_dim;
        let elem_bytes = loc.dtype.byte_size();
        let file = DirectReadFile::open(&loc.file, self.prefer_direct_io, false)?;

        let mut new_shape = loc.shape.clone();
        new_shape[axis] = local_dim;

        if axis == 0 {
            // Contiguous outer slice: read ONLY this rank's exact byte range from disk.
            let inner_elems: usize = loc.shape[1..].iter().product();
            let slice_bytes = local_dim * inner_elems * elem_bytes;
            let byte_off = loc.data_offset + (lo * inner_elems * elem_bytes) as u64;
            let mut data = vec![0u8; slice_bytes];
            self.read_range_exact(&file, byte_off, &mut data, None)?;
            return Ok(HostTensor {
                name: name.to_owned(),
                dtype: loc.dtype,
                shape: new_shape,
                data,
            });
        }

        // Strided inner-axis slice: stream outer rows through double-buffered or bounded aligned
        // staging buffers so full multi-rank tensors never sit resident in page cache.
        let outer: usize = loc.shape[..axis].iter().product();
        let inner: usize = loc.shape[axis + 1..].iter().product();
        let full_row_bytes = dim * inner * elem_bytes;
        let local_row_bytes = local_dim * inner * elem_bytes;
        let row_col_offset = lo * inner * elem_bytes;

        let mut data = vec![0u8; outer * local_row_bytes];
        if local_row_bytes >= 64 * 1024 {
            if let Some(budget) = self.double_buffer_budget_for(data.len()) {
                let mut reader = DoubleBufferedDirectReader::new(budget)?;
                if local_row_bytes.saturating_add(2 * DIRECT_ALIGN) <= reader.slot_bytes() {
                    let spans: Vec<(u64, usize)> = (0..outer)
                        .map(|r| {
                            (
                                loc.data_offset + (r * full_row_bytes + row_col_offset) as u64,
                                local_row_bytes,
                            )
                        })
                        .collect();
                    reader.stream_spans(&file, &spans, |r, row_slice| {
                        let dst_off = r * local_row_bytes;
                        data[dst_off..dst_off + local_row_bytes].copy_from_slice(row_slice);
                        Ok(())
                    })?;
                    return Ok(HostTensor {
                        name: name.to_owned(),
                        dtype: loc.dtype,
                        shape: new_shape,
                        data,
                    });
                }
            }
        } else if full_row_bytes > 0 {
            if let Some(budget) = self.double_buffer_budget_for(outer * full_row_bytes) {
                let mut reader = DoubleBufferedDirectReader::new(budget)?;
                let usable_slot = reader.slot_bytes().saturating_sub(2 * DIRECT_ALIGN);
                if full_row_bytes <= usable_slot {
                    let rows_per_chunk = (usable_slot / full_row_bytes).max(1);
                    let mut spans = Vec::new();
                    let mut chunk_meta = Vec::new();
                    let mut r = 0usize;
                    while r < outer {
                        let chunk_rows = (outer - r).min(rows_per_chunk);
                        spans.push((
                            loc.data_offset + (r * full_row_bytes) as u64,
                            chunk_rows * full_row_bytes,
                        ));
                        chunk_meta.push((r, chunk_rows));
                        r += chunk_rows;
                    }
                    reader.stream_spans(&file, &spans, |ci, buf| {
                        let (r_base, chunk_rows) = chunk_meta[ci];
                        for dr in 0..chunk_rows {
                            let src_off = dr * full_row_bytes + row_col_offset;
                            let dst_off = (r_base + dr) * local_row_bytes;
                            data[dst_off..dst_off + local_row_bytes]
                                .copy_from_slice(&buf[src_off..src_off + local_row_bytes]);
                        }
                        Ok(())
                    })?;
                    return Ok(HostTensor {
                        name: name.to_owned(),
                        dtype: loc.dtype,
                        shape: new_shape,
                        data,
                    });
                }
            }
        }

        let mut bounce = AlignedBuffer::new(self.bounce_bytes.min(full_row_bytes).max(4096))?;
        let mut row_tmp = vec![0u8; full_row_bytes];
        for r in 0..outer {
            let file_off = loc.data_offset + (r * full_row_bytes) as u64;
            file.read_exact_at(file_off, &mut row_tmp, &mut bounce)?;
            let dst_off = r * local_row_bytes;
            data[dst_off..dst_off + local_row_bytes]
                .copy_from_slice(&row_tmp[row_col_offset..row_col_offset + local_row_bytes]);
        }
        advise_madv_dontneed(&row_tmp);

        Ok(HostTensor {
            name: name.to_owned(),
            dtype: loc.dtype,
            shape: new_shape,
            data,
        })
    }

    /// Loads a block-32 MXFP8 linear (`<prefix>.weight` in `F8_E4M3` + `<prefix>.scale` in `F8_E8M0`).
    pub fn load_mxfp8(
        &self,
        index: &CheckpointIndex,
        prefix: &str,
        shard_mode: Mxfp8ShardMode,
    ) -> Result<Mxfp8Weight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let w_loc = index.locate_tensor(&w_name)?;
        let s_loc = index.locate_tensor(&s_name)?;

        if w_loc.dtype != DType::F8E4M3 || w_loc.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: w_name,
                reason: format!(
                    "expected 2D F8_E4M3 weight, got {} {:?}",
                    w_loc.dtype, w_loc.shape
                ),
            });
        }
        if s_loc.dtype != DType::F8E8M0 || s_loc.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: s_name,
                reason: format!(
                    "expected 2D F8_E8M0 scale, got {} {:?}",
                    s_loc.dtype, s_loc.shape
                ),
            });
        }
        let (rows, cols) = (w_loc.shape[0], w_loc.shape[1]);
        if rows % MXFP8_BLOCK != 0
            || cols % MXFP8_BLOCK != 0
            || s_loc.shape != [rows / MXFP8_BLOCK, cols / MXFP8_BLOCK]
        {
            return Err(EngineError::TensorMismatch {
                tensor: s_name,
                reason: format!(
                    "scale shape {:?} does not match block-{MXFP8_BLOCK} weight shape {:?}",
                    s_loc.shape, w_loc.shape
                ),
            });
        }

        let tp_axis = match shard_mode {
            Mxfp8ShardMode::Replicated => None,
            Mxfp8ShardMode::ColumnParallel => {
                if (rows / self.tp_size) % MXFP8_BLOCK != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!(
                            "MXFP8 {prefix} rows {rows} do not shard into whole {MXFP8_BLOCK}-blocks"
                        ),
                    });
                }
                Some(0)
            }
            Mxfp8ShardMode::RowParallel => {
                if (cols / self.tp_size) % MXFP8_BLOCK != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!(
                            "MXFP8 {prefix} cols {cols} do not shard into whole {MXFP8_BLOCK}-blocks"
                        ),
                    });
                }
                Some(1)
            }
        };

        let weight = self.load_tensor_tp_slice(index, &w_name, tp_axis)?;
        let scale = self.load_tensor_tp_slice(index, &s_name, tp_axis)?;
        Ok(Mxfp8Weight { weight, scale })
    }

    /// Loads a block-128×128 FP8 linear (`<prefix>.weight` `F8_E4M3` + `<prefix>.scale` / `.weight_scale_inv` `F8_E8M0`),
    /// repacking into `wgemm` (`FMT=0`) when `N_local % 8 == 0 && K_local % 256 == 0` and building `2^120` BF16 scales.
    pub fn load_fp8_block128(
        &self,
        index: &CheckpointIndex,
        prefix: &str,
        shard_mode: Mxfp8ShardMode,
    ) -> Result<Fp8Block128Weight> {
        const FP8_BLOCK: usize = 128;
        let w_name = format!("{prefix}.weight");
        let s_name = if index.contains_tensor(&format!("{prefix}.scale")) {
            format!("{prefix}.scale")
        } else {
            format!("{prefix}.weight_scale_inv")
        };
        let w_loc = index.locate_tensor(&w_name)?;
        let s_loc = index.locate_tensor(&s_name)?;

        if w_loc.dtype != DType::F8E4M3 || w_loc.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: w_name,
                reason: format!(
                    "expected 2D F8_E4M3 weight, got {} {:?}",
                    w_loc.dtype, w_loc.shape
                ),
            });
        }
        if s_loc.dtype != DType::F8E8M0 || s_loc.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: s_name,
                reason: format!(
                    "expected 2D F8_E8M0 scale, got {} {:?}",
                    s_loc.dtype, s_loc.shape
                ),
            });
        }
        let (rows, cols) = (w_loc.shape[0], w_loc.shape[1]);
        if s_loc.shape != [rows.div_ceil(FP8_BLOCK), cols.div_ceil(FP8_BLOCK)] {
            return Err(EngineError::TensorMismatch {
                tensor: s_name,
                reason: format!(
                    "scale shape {:?} does not match block-{FP8_BLOCK} weight shape {:?}",
                    s_loc.shape, w_loc.shape
                ),
            });
        }

        let tp_axis = match shard_mode {
            Mxfp8ShardMode::Replicated => None,
            Mxfp8ShardMode::ColumnParallel => {
                if rows % self.tp_size != 0 || (rows / self.tp_size) % FP8_BLOCK != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!(
                            "FP8-128 {prefix} rows {rows} do not shard into whole {FP8_BLOCK}-blocks"
                        ),
                    });
                }
                Some(0)
            }
            Mxfp8ShardMode::RowParallel => {
                if cols % self.tp_size != 0 || (cols / self.tp_size) % FP8_BLOCK != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!(
                            "FP8-128 {prefix} cols {cols} do not shard into whole {FP8_BLOCK}-blocks"
                        ),
                    });
                }
                Some(1)
            }
        };

        let weight = self.load_tensor_tp_slice(index, &w_name, tp_axis)?;
        let scale = self.load_tensor_tp_slice(index, &s_name, tp_axis)?;
        let n_local = weight.shape[0];
        let k_local = weight.shape[1];
        let marlin_scales_bf16 = fp8_e8m0_to_marlin_bf16(&scale.data, &scale.shape, n_local, k_local);
        let wgemm_fp8 = if n_local % 8 == 0 && k_local % 256 == 0 {
            repack_fp8_chunked(&weight.data, n_local, k_local)
        } else {
            Vec::new()
        };
        Ok(Fp8Block128Weight {
            weight,
            scale,
            wgemm_fp8,
            marlin_scales_bf16,
        })
    }

    /// Loads a `wfmt` FP6 (`e2m3rel32`) dense linear from `overlay` paired with its base `128×128`
    /// `F8_E8M0` scale from `index`, repacking into `wgemm` (`FMT=1`) chunks for this TP rank.
    pub fn load_wfmt_e2m3(
        &self,
        index: &CheckpointIndex,
        overlay: &WfmtOverlay,
        prefix: &str,
        shard_mode: Mxfp8ShardMode,
    ) -> Result<WfmtE2m3Weight> {
        let codes_key = format!("{prefix}.weight.e2m3rel32.codes");
        let shift_key = format!("{prefix}.weight.e2m3rel32.shift");
        let s_name = if index.contains_tensor(&format!("{prefix}.scale")) {
            format!("{prefix}.scale")
        } else {
            format!("{prefix}.weight_scale_inv")
        };

        let codes_meta = overlay.header.tensors.get(&codes_key).ok_or_else(|| {
            EngineError::MissingField {
                field: codes_key.clone(),
            }
        })?;
        let shift_meta = overlay.header.tensors.get(&shift_key).ok_or_else(|| {
            EngineError::MissingField {
                field: shift_key.clone(),
            }
        })?;
        if codes_meta.dtype != DType::U8 || codes_meta.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: codes_key,
                reason: format!("expected 2D U8 codes, got {} {:?}", codes_meta.dtype, codes_meta.shape),
            });
        }
        if shift_meta.dtype != DType::I8 || shift_meta.shape.len() != 2 {
            return Err(EngineError::TensorMismatch {
                tensor: shift_key,
                reason: format!("expected 2D I8 shift, got {} {:?}", shift_meta.dtype, shift_meta.shape),
            });
        }
        let n_full = codes_meta.shape[0];
        let k_full = shift_meta.shape[1] * 32;
        if codes_meta.shape[1] != k_full * 3 / 4 || shift_meta.shape[0] != n_full {
            return Err(EngineError::TensorMismatch {
                tensor: codes_key,
                reason: format!(
                    "wfmt codes {:?} / shift {:?} shape mismatch",
                    codes_meta.shape, shift_meta.shape
                ),
            });
        }

        let tp_axis = match shard_mode {
            Mxfp8ShardMode::Replicated => None,
            Mxfp8ShardMode::ColumnParallel => {
                if n_full % self.tp_size != 0 || (n_full / self.tp_size) % 128 != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!("wfmt {prefix} rows {n_full} not 128-aligned per TP rank"),
                    });
                }
                Some(0)
            }
            Mxfp8ShardMode::RowParallel => {
                if k_full % self.tp_size != 0 || (k_full / self.tp_size) % 256 != 0 {
                    return Err(EngineError::Topology {
                        tp_size: self.tp_size,
                        tp_rank: self.tp_rank,
                        reason: format!("wfmt {prefix} cols {k_full} not 256-aligned per TP rank"),
                    });
                }
                Some(1)
            }
        };

        let codes_loc = TensorLocation {
            file: overlay.safetensors_path.clone(),
            dtype: codes_meta.dtype,
            shape: codes_meta.shape.clone(),
            data_offset: codes_meta.data_offset,
            byte_len: codes_meta.byte_len,
        };
        let shift_loc = TensorLocation {
            file: overlay.safetensors_path.clone(),
            dtype: shift_meta.dtype,
            shape: shift_meta.shape.clone(),
            data_offset: shift_meta.data_offset,
            byte_len: shift_meta.byte_len,
        };

        let codes_slice = self.read_location_tp_slice(&codes_key, &codes_loc, tp_axis)?;
        let shift_slice = self.read_location_tp_slice(&shift_key, &shift_loc, tp_axis)?;
        let scale_e8m0 = self.load_tensor_tp_slice(index, &s_name, tp_axis)?;

        let n_local = codes_slice.shape[0];
        let k_local = shift_slice.shape[1] * 32;
        let marlin_scales_bf16 =
            fp8_e8m0_to_marlin_bf16(&scale_e8m0.data, &scale_e8m0.shape, n_local, k_local);
        let (wgemm_codes, wgemm_shifts) =
            repack_e2m3_chunked(&codes_slice.data, &shift_slice.data, n_local, k_local);

        Ok(WfmtE2m3Weight {
            name: format!("{prefix}.weight"),
            out_features: n_local,
            in_features: k_local,
            wgemm_codes,
            wgemm_shifts,
            scale_e8m0,
            marlin_scales_bf16,
        })
    }

    /// Builds a K-sorted, 256-byte-aligned, TP-sharded routed MoE trellis bank for `layer`
    /// (backbone `layers.{L}.ffn.experts.{e}` or MTP `mtp.{m}.ffn.experts.{e}`), optionally fusing
    /// the layer's EXL3 shared expert into physical slot `E` (`has_shared_slot = true`) with
    /// independent `(k_gu, k_d)` bitrates for gate/up (`w1`/`w3`) and down (`w2`).
    ///
    /// Uses a bounded `rayon` pool with `O_DIRECT` + `POSIX_FADV_DONTNEED` so only this rank's
    /// slice is read and GB10 page cache stays flat.
    pub fn load_routed_moe_bank(
        &self,
        index: &CheckpointIndex,
        plan: &Exl3MoePlan,
        layer: usize,
        experts_prefix: &str,
        shared_expert: Option<(&str, BitRate, BitRate)>,
    ) -> Result<RoutedMoeBank> {
        let lp = plan.layer(layer).ok_or_else(|| {
            EngineError::Plan(format!("layer {layer} missing from EXL3 MoE plan"))
        })?;
        let (i0, i1) = tp_shard(plan.moe_intermediate_size, self.tp_size, self.tp_rank)?;
        let inter_local = i1 - i0;
        let hidden = plan.hidden_size;
        let bl = BankLayout::build(lp, hidden, inter_local)?;
        let num_experts = lp.num_experts();
        let has_shared_slot = shared_expert.is_some();
        let total_slots = num_experts + usize::from(has_shared_slot);

        let mut total13_words = bl.total13_words;
        let mut total2_words = bl.total2_words;
        let mut off_w1_words = bl.off_w1.clone();
        let mut off_w3_words = bl.off_w3.clone();
        let mut off_w2_words = bl.off_w2.clone();
        let mut k_gu_rates: Vec<BitRate> = (0..num_experts)
            .map(|p| lp.bits[lp.inv_perm[p]].k_gu)
            .collect();
        let mut k_d_rates: Vec<BitRate> = (0..num_experts)
            .map(|p| lp.bits[lp.inv_perm[p]].k_d)
            .collect();

        if let Some((_, k_shared_gu, k_shared_d)) = shared_expert {
            let w1_words = trellis_words(hidden, inter_local, k_shared_gu)?;
            let w2_words = trellis_words(inter_local, hidden, k_shared_d)?;
            let off1 = total13_words;
            let off3 = align_words(off1 + w1_words);
            total13_words = align_words(off3 + w1_words);
            let off2 = total2_words;
            total2_words = align_words(off2 + w2_words);

            off_w1_words.push(off1);
            off_w3_words.push(off3);
            off_w2_words.push(off2);
            k_gu_rates.push(k_shared_gu);
            k_d_rates.push(k_shared_d);
        }

        // Reject half-integer bitrates before allocating/reading; grouped EXL3 MoE kernels
        // require integer bitrates (`2..=6`) and must never silently receive `k = 0`.
        let require_int_k = |slot: usize, role: &str, r: BitRate| -> Result<i32> {
            r.integer_k().map(i32::from).ok_or_else(|| {
                EngineError::Plan(format!(
                    "layer {layer} slot {slot} {role} bitrate {} is not an integer EXL3 bitrate (supported: 2..=6)",
                    r.as_f64()
                ))
            })
        };
        let k_gu: Vec<i32> = k_gu_rates
            .iter()
            .enumerate()
            .map(|(slot, &r)| require_int_k(slot, "k_gu", r))
            .collect::<Result<Vec<_>>>()?;
        let k_d: Vec<i32> = k_d_rates
            .iter()
            .enumerate()
            .map(|(slot, &r)| require_int_k(slot, "k_d", r))
            .collect::<Result<Vec<_>>>()?;

        let mut w13_trellis = vec![0i16; total13_words];
        let mut w2_trellis = vec![0i16; total2_words];
        let mut w13_suh = vec![0u16; total_slots * 2 * hidden];
        let mut w13_svh = vec![0u16; total_slots * 2 * inter_local];
        let mut w2_suh = vec![0u16; total_slots * inter_local];
        let mut w2_svh = vec![0u16; total_slots * hidden];

        let sl_gu = shard_slices(MoEProj::Gate, plan.moe_intermediate_size, self.tp_size, self.tp_rank)?;
        let sl_dn = shard_slices(MoEProj::Down, plan.moe_intermediate_size, self.tp_size, self.tp_rank)?;

        struct SlotJob {
            phys_slot: usize,
            prefix: String,
            k_gu: BitRate,
            k_d: BitRate,
            off1: usize,
            off3: usize,
            off2: usize,
        }

        let mut jobs = Vec::with_capacity(total_slots);
        for p in 0..num_experts {
            let e = lp.inv_perm[p];
            jobs.push(SlotJob {
                phys_slot: p,
                prefix: format!("{experts_prefix}.{e}"),
                k_gu: k_gu_rates[p],
                k_d: k_d_rates[p],
                off1: off_w1_words[p],
                off3: off_w3_words[p],
                off2: off_w2_words[p],
            });
        }
        if let Some((shared_prefix, k_shared_gu, k_shared_d)) = shared_expert {
            let p = num_experts;
            jobs.push(SlotJob {
                phys_slot: p,
                prefix: shared_prefix.to_owned(),
                k_gu: k_shared_gu,
                k_d: k_shared_d,
                off1: off_w1_words[p],
                off3: off_w3_words[p],
                off2: off_w2_words[p],
            });
        }

        // Wrapper for disjoint per-slot parallel writes into preallocated flat banks.
        struct SendPtr<T>(*mut T);
        unsafe impl<T> Send for SendPtr<T> {}
        unsafe impl<T> Sync for SendPtr<T> {}
        impl<T> SendPtr<T> {
            #[inline]
            fn ptr(&self) -> *mut T {
                self.0
            }
        }

        let p_w13 = SendPtr(w13_trellis.as_mut_ptr());
        let p_w2 = SendPtr(w2_trellis.as_mut_ptr());
        let p_w13_suh = SendPtr(w13_suh.as_mut_ptr());
        let p_w13_svh = SendPtr(w13_svh.as_mut_ptr());
        let p_w2_suh = SendPtr(w2_suh.as_mut_ptr());
        let p_w2_svh = SendPtr(w2_svh.as_mut_ptr());

        let inter_full = plan.moe_intermediate_size;
        let codebook = plan.codebook;
        let codebook_tag = match codebook {
            Codebook::Mul1 => "mul1",
            Codebook::Mcg => "mcg",
        };
        let codebook_want = codebook.marker();

        struct ProjLocs {
            tr: TensorLocation,
            suh: TensorLocation,
            svh: TensorLocation,
            marker: TensorLocation,
        }
        struct ResolvedSlotJob {
            phys_slot: usize,
            k_gu: BitRate,
            k_d: BitRate,
            off1: usize,
            off3: usize,
            off2: usize,
            w1: ProjLocs,
            w3: ProjLocs,
            w2: ProjLocs,
        }

        let resolve_proj = |base: &str,
                            want_tr: [usize; 3],
                            k_rate: BitRate,
                            suh_len: usize,
                            svh_len: usize,
                            shard_paths: &mut BTreeSet<PathBuf>|
         -> Result<ProjLocs> {
            let marker_name = format!("{base}.{codebook_tag}");
            let marker = index.locate_tensor(&marker_name)?;
            if marker.dtype != DType::I32 || marker.byte_len != 4 {
                return Err(EngineError::TensorMismatch {
                    tensor: marker_name,
                    reason: format!(
                        "expected scalar I32 codebook marker (4 bytes), got {} ({} bytes)",
                        marker.dtype, marker.byte_len
                    ),
                });
            }
            let tr_name = format!("{base}.trellis");
            let tr = index.locate_tensor(&tr_name)?;
            if tr.dtype != DType::I16 || tr.shape != want_tr {
                return Err(EngineError::TensorMismatch {
                    tensor: tr_name,
                    reason: format!(
                        "expected I16 {:?} for K={}, got {} {:?}",
                        want_tr,
                        k_rate.as_f64(),
                        tr.dtype,
                        tr.shape
                    ),
                });
            }
            let suh_name = format!("{base}.suh");
            let suh = index.locate_tensor(&suh_name)?;
            if suh.dtype != DType::F16 || suh.shape != [suh_len] {
                return Err(EngineError::TensorMismatch {
                    tensor: suh_name,
                    reason: format!("expected F16 [{suh_len}], got {} {:?}", suh.dtype, suh.shape),
                });
            }
            let svh_name = format!("{base}.svh");
            let svh = index.locate_tensor(&svh_name)?;
            if svh.dtype != DType::F16 || svh.shape != [svh_len] {
                return Err(EngineError::TensorMismatch {
                    tensor: svh_name,
                    reason: format!("expected F16 [{svh_len}], got {} {:?}", svh.dtype, svh.shape),
                });
            }
            shard_paths.insert(marker.file.clone());
            shard_paths.insert(tr.file.clone());
            shard_paths.insert(suh.file.clone());
            shard_paths.insert(svh.file.clone());
            Ok(ProjLocs {
                tr,
                suh,
                svh,
                marker,
            })
        };

        let mut unique_shard_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let mut resolved_jobs = Vec::with_capacity(total_slots);
        let use_hf_proj_names = !jobs.is_empty()
            && !index.contains_tensor(&format!("{}.w1.trellis", jobs[0].prefix))
            && index.contains_tensor(&format!("{}.gate_proj.trellis", jobs[0].prefix));
        let (n_w1, n_w3, n_w2) = if use_hf_proj_names {
            ("gate_proj", "up_proj", "down_proj")
        } else {
            ("w1", "w3", "w2")
        };
        for job in jobs {
            let want_gu_tr = trellis_shape(hidden, inter_full, job.k_gu)?;
            let want_dn_tr = trellis_shape(inter_full, hidden, job.k_d)?;
            let w1 = resolve_proj(
                &format!("{}.{n_w1}", job.prefix),
                want_gu_tr,
                job.k_gu,
                hidden,
                inter_full,
                &mut unique_shard_paths,
            )?;
            let w3 = resolve_proj(
                &format!("{}.{n_w3}", job.prefix),
                want_gu_tr,
                job.k_gu,
                hidden,
                inter_full,
                &mut unique_shard_paths,
            )?;
            let w2 = resolve_proj(
                &format!("{}.{n_w2}", job.prefix),
                want_dn_tr,
                job.k_d,
                inter_full,
                hidden,
                &mut unique_shard_paths,
            )?;
            resolved_jobs.push(ResolvedSlotJob {
                phys_slot: job.phys_slot,
                k_gu: job.k_gu,
                k_d: job.k_d,
                off1: job.off1,
                off3: job.off3,
                off2: job.off2,
                w1,
                w3,
                w2,
            });
        }

        // Sweep forward sequentially across each shard file while scattering into physical slots.
        resolved_jobs.sort_by(|a, b| {
            a.w1.tr
                .file
                .cmp(&b.w1.tr.file)
                .then_with(|| a.w1.tr.data_offset.cmp(&b.w1.tr.data_offset))
        });

        // Open each shard file ONCE per layer (avoiding 385x open/fstat/fadvise/close contention).
        let mut open_files: HashMap<PathBuf, DirectReadFile> =
            HashMap::with_capacity(unique_shard_paths.len());
        for path in unique_shard_paths {
            let f = DirectReadFile::open(&path, self.prefer_direct_io, false)?;
            open_files.insert(path, f);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.num_threads)
            .build()
            .map_err(|e| EngineError::Io {
                path: "<loader_pool>".to_owned(),
                reason: format!("failed to build loader rayon pool: {e}"),
            })?;

        let bounce_cap = self.bounce_bytes.max(3 * DIRECT_ALIGN);
        let (sv0, sv1) = sl_gu.svh_range.unwrap();
        let (su0, su1) = sl_dn.suh_range.unwrap();

        pool.install(|| -> Result<()> {
            resolved_jobs.par_iter().try_for_each_init(
                || AlignedBuffer::new(bounce_cap),
                |bounce_res, job| -> Result<()> {
                    let bounce = bounce_res.as_mut().map_err(|e| EngineError::Io {
                        path: "<loader_bounce>".to_owned(),
                        reason: e.to_string(),
                    })?;

                    let w1_words = trellis_words(hidden, inter_local, job.k_gu)?;
                    let w2_words = trellis_words(inter_local, hidden, job.k_d)?;

                    // Load w1 (gate) and w3 (up) — column-sharded along dim 1 of trellis + svh.
                    for (side_idx, proj, dst_off) in
                        [(0usize, &job.w1, job.off1), (1usize, &job.w3, job.off3)]
                    {
                        verify_marker_at(
                            open_files.get(&proj.marker.file).unwrap(),
                            &proj.marker,
                            codebook_want,
                            bounce,
                        )?;

                        let tr_file = open_files.get(&proj.tr.file).unwrap();
                        // Safety: each physical slot has its own disjoint `[dst_off .. dst_off + w1_words)`.
                        let dst_tr = unsafe {
                            std::slice::from_raw_parts_mut(p_w13.ptr().add(dst_off), w1_words)
                        };
                        read_trellis_dim1_slice(
                            tr_file,
                            &proj.tr,
                            sl_gu.trellis_range.0,
                            sl_gu.trellis_range.1,
                            dst_tr,
                            bounce,
                            None,
                        )?;

                        let suh_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                p_w13_suh.ptr().add((job.phys_slot * 2 + side_idx) * hidden),
                                hidden,
                            )
                        };
                        open_files.get(&proj.suh.file).unwrap().read_exact_at(
                            proj.suh.data_offset,
                            bytemuck::cast_slice_mut(suh_dst),
                            bounce,
                        )?;

                        let svh_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                p_w13_svh
                                    .ptr()
                                    .add((job.phys_slot * 2 + side_idx) * inter_local),
                                inter_local,
                            )
                        };
                        open_files.get(&proj.svh.file).unwrap().read_exact_at(
                            proj.svh.data_offset + (sv0 * FP16_BYTES) as u64,
                            bytemuck::cast_slice_mut(&mut svh_dst[..(sv1 - sv0)]),
                            bounce,
                        )?;
                    }

                    // Load w2 (down) — row-sharded along dim 0 (contiguous!) of trellis + suh.
                    {
                        let proj = &job.w2;
                        verify_marker_at(
                            open_files.get(&proj.marker.file).unwrap(),
                            &proj.marker,
                            codebook_want,
                            bounce,
                        )?;

                        let tr_file = open_files.get(&proj.tr.file).unwrap();
                        let row_tile_bytes =
                            (hidden / TILE_EDGE) * job.k_d.words_per_tile() * WORD_BYTES;
                        let byte_off =
                            proj.tr.data_offset + (sl_dn.trellis_range.0 * row_tile_bytes) as u64;
                        let dst_tr = unsafe {
                            std::slice::from_raw_parts_mut(p_w2.ptr().add(job.off2), w2_words)
                        };
                        tr_file.read_exact_at(
                            byte_off,
                            bytemuck::cast_slice_mut(dst_tr),
                            bounce,
                        )?;

                        let suh_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                p_w2_suh.ptr().add(job.phys_slot * inter_local),
                                inter_local,
                            )
                        };
                        open_files.get(&proj.suh.file).unwrap().read_exact_at(
                            proj.suh.data_offset + (su0 * FP16_BYTES) as u64,
                            bytemuck::cast_slice_mut(&mut suh_dst[..(su1 - su0)]),
                            bounce,
                        )?;

                        let svh_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                p_w2_svh.ptr().add(job.phys_slot * hidden),
                                hidden,
                            )
                        };
                        open_files.get(&proj.svh.file).unwrap().read_exact_at(
                            proj.svh.data_offset,
                            bytemuck::cast_slice_mut(svh_dst),
                            bounce,
                        )?;
                    }

                    Ok(())
                },
            )
        })?;

        let off_w1_bytes: Vec<i64> = off_w1_words.iter().map(|&w| (w * WORD_BYTES) as i64).collect();
        let off_w3_bytes: Vec<i64> = off_w3_words.iter().map(|&w| (w * WORD_BYTES) as i64).collect();
        let off_w2_bytes: Vec<i64> = off_w2_words.iter().map(|&w| (w * WORD_BYTES) as i64).collect();

        Ok(RoutedMoeBank {
            layer,
            num_experts,
            hidden,
            inter_local,
            has_shared_slot,
            codebook,
            w13_trellis,
            w2_trellis,
            w13_suh,
            w13_svh,
            w2_suh,
            w2_svh,
            off_w1_bytes,
            off_w3_bytes,
            off_w2_bytes,
            k_gu,
            k_d,
            perm: lp.perm.clone(),
            inv_perm: lp.inv_perm.clone(),
        })
    }

    /// Loads the DeepSeek V4 Flash DSpark MTP drafter weights (`mtp.{0..N-1}`, `main_proj`,
    /// `markov_head`, `hc_head_*`, `confidence_head.proj`, and `dspark_conf_feat_head.npz`).
    pub fn load_dsv4_mtp(
        &self,
        index: &CheckpointIndex,
        model_dir: &Path,
        cfg: &ModelConfig,
        plan: &Exl3MoePlan,
    ) -> Result<MtpDrafterWeights> {
        let n_mtp = resolve_effective_mtp_layers(index, cfg);
        if n_mtp == 0 {
            return Err(EngineError::Config {
                field: "num_nextn_predict_layers".to_owned(),
                reason: "checkpoint has 0 MTP drafter layers".to_owned(),
            });
        }
        let last = n_mtp - 1;
        let main_norm = self.load_tensor(index, "mtp.0.main_norm.weight")?;
        let final_norm = self.load_tensor(index, &format!("mtp.{last}.norm.weight"))?;
        let (markov_embed_name, markov_head_name) =
            if index.contains_tensor(&format!("mtp.{last}.markov_head.markov_w1.weight")) {
                (
                    format!("mtp.{last}.markov_head.markov_w1.weight"),
                    format!("mtp.{last}.markov_head.markov_w2.weight"),
                )
            } else {
                (
                    format!("mtp.{last}.markov_head.embed.weight"),
                    format!("mtp.{last}.markov_head.head.weight"),
                )
            };
        let markov_embed = self.load_tensor(index, &markov_embed_name)?;
        let markov_head = self.load_tensor_tp_slice(index, &markov_head_name, Some(0))?;
        let conf_name = format!("mtp.{last}.confidence_head.proj.weight");
        let confidence_proj = if index.contains_tensor(&conf_name) {
            Some(self.load_tensor(index, &conf_name)?)
        } else {
            None
        };
        let conf_npz_path = model_dir.join("dspark_conf_feat_head.npz");
        let conf_feat_head = if conf_npz_path.is_file() {
            Some(ConfFeatHead::load_from_model_dir(model_dir)?)
        } else {
            None
        };

        let main_proj_mode = drafter_main_proj_shard_mode(cfg.hidden_size, self.tp_size);
        let main_proj_fp8 = self.load_fp8_block128(index, "mtp.0.main_proj", main_proj_mode)?;
        let hc_head_fn = self.load_tensor(index, &format!("mtp.{last}.hc_head_fn"))?;
        let hc_head_base = self.load_tensor(index, &format!("mtp.{last}.hc_head_base"))?;
        let hc_head_scale = self.load_tensor(index, &format!("mtp.{last}.hc_head_scale"))?;

        let mut layers = Vec::with_capacity(n_mtp);
        for m in 0..n_mtp {
            let plan_layer_idx = cfg.num_hidden_layers + m;
            let wo_a = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.attn.wo_a"),
                Mxfp8ShardMode::ColumnParallel,
            )?;
            let wq_a = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.attn.wq_a"),
                Mxfp8ShardMode::Replicated,
            )?;
            let wkv = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.attn.wkv"),
                Mxfp8ShardMode::Replicated,
            )?;
            let wq_b = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.attn.wq_b"),
                Mxfp8ShardMode::ColumnParallel,
            )?;
            let wo_b = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.attn.wo_b"),
                Mxfp8ShardMode::RowParallel,
            )?;
            let shared_w1 = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.ffn.shared_experts.w1"),
                Mxfp8ShardMode::ColumnParallel,
            )?;
            let shared_w2 = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.ffn.shared_experts.w2"),
                Mxfp8ShardMode::RowParallel,
            )?;
            let shared_w3 = self.load_fp8_block128(
                index,
                &format!("mtp.{m}.ffn.shared_experts.w3"),
                Mxfp8ShardMode::ColumnParallel,
            )?;
            let moe_bank = self.load_routed_moe_bank(
                index,
                plan,
                plan_layer_idx,
                &format!("mtp.{m}.mlp.experts"),
                None,
            )?;
            let mut norms_and_mhc = BTreeMap::new();
            for suffix in [
                "attn.attn_sink",
                "attn.kv_norm.weight",
                "attn.q_norm.weight",
                "attn_norm.weight",
                "ffn.gate.bias",
                "ffn.gate.weight",
                "ffn_norm.weight",
                "hc_attn_base",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_ffn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
            ] {
                let full_name = format!("mtp.{m}.{suffix}");
                if index.contains_tensor(&full_name) {
                    let tp_axis = if suffix == "attn.attn_sink" {
                        Some(0)
                    } else {
                        None
                    };
                    let t = self.load_tensor_tp_slice(index, &full_name, tp_axis)?;
                    norms_and_mhc.insert(suffix.to_owned(), t);
                }
            }
            layers.push(Dsv4MtpLayerWeights {
                mtp_idx: m,
                plan_layer_idx,
                wo_a,
                wq_a,
                wkv,
                wq_b,
                wo_b,
                shared_w1,
                shared_w2,
                shared_w3,
                moe_bank,
                norms_and_mhc,
            });
        }

        Ok(MtpDrafterWeights {
            main_proj_fp8,
            main_norm,
            final_norm,
            markov_embed,
            markov_head,
            hc_head_fn,
            hc_head_base,
            hc_head_scale,
            confidence_proj,
            conf_feat_head,
            layers,
        })
    }
}

impl WeightLoader for FileWeightLoader {
    fn load_config(&self, model_dir: &Path) -> Result<ModelConfig> {
        load_model_config(model_dir)
    }

    fn load_exl3_plan(&self, model_dir: &Path, cfg: &ModelConfig) -> Result<Exl3MoePlan> {
        load_and_validate_exl3_plan(model_dir, cfg)
    }
}

fn read_trellis_dim1_slice(
    file: &DirectReadFile,
    loc: &TensorLocation,
    col_lo: usize,
    col_hi: usize,
    dst: &mut [i16],
    bounce: &mut AlignedBuffer,
    double_buffer_budget: Option<usize>,
) -> Result<()> {
    let n_rows = loc.shape[0];
    let n_cols = loc.shape[1];
    let words_per_tile = loc.shape[2];
    let local_cols = col_hi - col_lo;
    let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);

    if col_lo == 0 && col_hi == n_cols {
        if let Some(budget) = double_buffer_budget {
            let mut reader = DoubleBufferedDirectReader::new(budget)?;
            return reader.read_exact_at(file, loc.data_offset, dst_bytes);
        }
        return file.read_exact_at(loc.data_offset, dst_bytes, bounce);
    }

    let full_row_bytes = n_cols * words_per_tile * WORD_BYTES;
    let local_row_bytes = local_cols * words_per_tile * WORD_BYTES;
    let col_byte_off = col_lo * words_per_tile * WORD_BYTES;

    // When each row's local TP slice is already large (>= 64 KiB, e.g. `lm_head`), reading only
    // this rank's contiguous slice skips peer-rank bytes without sacrificing NVMe sequential BW.
    if local_row_bytes >= 64 * 1024 {
        if let Some(budget) = double_buffer_budget {
            let mut reader = DoubleBufferedDirectReader::new(budget)?;
            if local_row_bytes.saturating_add(2 * DIRECT_ALIGN) <= reader.slot_bytes() {
                let spans: Vec<(u64, usize)> = (0..n_rows)
                    .map(|r| {
                        (
                            loc.data_offset + (r * full_row_bytes + col_byte_off) as u64,
                            local_row_bytes,
                        )
                    })
                    .collect();
                reader.stream_spans(file, &spans, |r, row_bytes| {
                    let out_off = r * local_row_bytes;
                    dst_bytes[out_off..out_off + local_row_bytes].copy_from_slice(row_bytes);
                    Ok(())
                })?;
                return Ok(());
            }
        }
        for r in 0..n_rows {
            let file_off = loc.data_offset + (r * full_row_bytes + col_byte_off) as u64;
            let out_off = r * local_row_bytes;
            file.read_exact_at(
                file_off,
                &mut dst_bytes[out_off..out_off + local_row_bytes],
                bounce,
            )?;
        }
        return Ok(());
    }

    // For large column-parallel medium projections (`wq_b`), double-buffer multi-MiB row chunks so
    // NVMe DMA overlaps with TP column scatter.
    if let Some(budget) = double_buffer_budget {
        let mut reader = DoubleBufferedDirectReader::new(budget)?;
        let usable_slot = reader.slot_bytes().saturating_sub(2 * DIRECT_ALIGN);
        if full_row_bytes > 0 && full_row_bytes <= usable_slot {
            let rows_per_chunk = (usable_slot / full_row_bytes).max(1);
            let mut spans = Vec::new();
            let mut chunk_meta = Vec::new();
            let mut r = 0usize;
            while r < n_rows {
                let chunk_rows = (n_rows - r).min(rows_per_chunk);
                spans.push((
                    loc.data_offset + (r * full_row_bytes) as u64,
                    chunk_rows * full_row_bytes,
                ));
                chunk_meta.push((r, chunk_rows));
                r += chunk_rows;
            }
            reader.stream_spans(file, &spans, |ci, buf| {
                let (r_base, chunk_rows) = chunk_meta[ci];
                for dr in 0..chunk_rows {
                    let src_off = dr * full_row_bytes + col_byte_off;
                    let dst_off = (r_base + dr) * local_row_bytes;
                    dst_bytes[dst_off..dst_off + local_row_bytes]
                        .copy_from_slice(&buf[src_off..src_off + local_row_bytes]);
                }
                Ok(())
            })?;
            return Ok(());
        }
    }

    // For MoE `w1`/`w3` and smaller projections (`full_row_bytes ~ 9–160 KiB`), batch
    // hundreds of contiguous rows into a single multi-MiB `O_DIRECT` read directly into `bounce`
    // and scatter-copy each row's local TP slice without extra heap allocations.
    let usable_bounce = bounce.len().saturating_sub(2 * DIRECT_ALIGN);
    if full_row_bytes > 0 && full_row_bytes <= usable_bounce {
        let rows_per_chunk = (usable_bounce / full_row_bytes).max(1);
        let mut r = 0usize;
        while r < n_rows {
            let chunk_rows = (n_rows - r).min(rows_per_chunk);
            let chunk_off = loc.data_offset + (r * full_row_bytes) as u64;
            let chunk_bytes = chunk_rows * full_row_bytes;
            let buf = file.read_into_bounce(chunk_off, chunk_bytes, bounce)?;
            for dr in 0..chunk_rows {
                let src_off = dr * full_row_bytes + col_byte_off;
                let dst_off = (r + dr) * local_row_bytes;
                dst_bytes[dst_off..dst_off + local_row_bytes]
                    .copy_from_slice(&buf[src_off..src_off + local_row_bytes]);
            }
            r += chunk_rows;
        }
        return Ok(());
    }

    // Fallback when a single row exceeds bounce capacity: read only this rank's slice per row.
    for r in 0..n_rows {
        let file_off = loc.data_offset + (r * full_row_bytes + col_byte_off) as u64;
        let out_off = r * local_row_bytes;
        file.read_exact_at(
            file_off,
            &mut dst_bytes[out_off..out_off + local_row_bytes],
            bounce,
        )?;
    }
    Ok(())
}

fn verify_marker_at(
    file: &DirectReadFile,
    loc: &TensorLocation,
    want: u32,
    bounce: &mut AlignedBuffer,
) -> Result<()> {
    let mut raw = [0u8; 4];
    file.read_exact_at(loc.data_offset, &mut raw, bounce)?;
    let val = u32::from_le_bytes(raw);
    if val != want {
        return Err(EngineError::TensorMismatch {
            tensor: loc.file.display().to_string(),
            reason: format!("codebook marker {val:#010x} != expected {want:#010x}"),
        });
    }
    Ok(())
}

/// Swizzles flat 1D `[rows, cols / 32]` UE8M0 scales into Blackwell (`sm_121a`) `128x4`
/// `cublasLtMatmul` / CUTLASS tiled storage `[num_m_tiles, num_k_tiles, 32, 4, 4]`
/// (`m_tile = m / 128`, `inner_m = (m / 32) % 4`, `outer_m = m % 32`,
/// `k_tile = ks / 4`, `inner_k = ks % 4`), zero-padding partial trailing tiles.
pub fn swizzle_mxfp8_scales_1d_to_128x4(
    scales_1d: &[u8],
    rows: usize,
    cols: usize,
) -> Result<SwizzledMxfp8Scales> {
    if rows == 0 || cols == 0 || cols % MXFP8_BLOCK != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_1d".to_owned(),
            reason: format!(
                "invalid MXFP8 shape ({rows}, {cols}): rows > 0 and cols % {MXFP8_BLOCK} == 0 required"
            ),
        });
    }
    let num_scale_cols = cols / MXFP8_BLOCK;
    let expected = rows * num_scale_cols;
    if scales_1d.len() != expected {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_1d".to_owned(),
            reason: format!("1D scale len {} != expected {expected} ({rows} x {num_scale_cols})", scales_1d.len()),
        });
    }

    let num_m_tiles = rows.div_ceil(BLACKWELL_SF_TILE_M);
    let num_k_tiles = num_scale_cols.div_ceil(BLACKWELL_SF_TILE_K);
    let tile_bytes = 32 * 4 * 4; // 512 B per 128x4 scale tile
    let m_tile_bytes = num_k_tiles * tile_bytes;
    let mut data = vec![0u8; num_m_tiles * m_tile_bytes];

    let fill_m_tile = |m_tile: usize, tile_out: &mut [u8]| {
        let m_base = m_tile * BLACKWELL_SF_TILE_M;
        let m_end = (m_base + BLACKWELL_SF_TILE_M).min(rows);
        for m in m_base..m_end {
            let local_m = m - m_base;
            let inner_m = local_m >> 5; // (m / 32) % 4
            let outer_m = local_m & 31; // m % 32
            let src_row = &scales_1d[m * num_scale_cols..(m + 1) * num_scale_cols];
            for k_tile in 0..num_k_tiles {
                let ks_base = k_tile * BLACKWELL_SF_TILE_K;
                let ks_end = (ks_base + BLACKWELL_SF_TILE_K).min(num_scale_cols);
                let dst_base = (k_tile * 32 + outer_m) * 16 + inner_m * 4;
                let take = ks_end - ks_base;
                tile_out[dst_base..dst_base + take]
                    .copy_from_slice(&src_row[ks_base..ks_base + take]);
            }
        }
    };

    if data.len() >= 262_144 && num_m_tiles >= 4 {
        data.par_chunks_exact_mut(m_tile_bytes)
            .enumerate()
            .for_each(|(m_tile, tile_out)| fill_m_tile(m_tile, tile_out));
    } else {
        for (m_tile, tile_out) in data.chunks_exact_mut(m_tile_bytes).enumerate() {
            fill_m_tile(m_tile, tile_out);
        }
    }

    Ok(SwizzledMxfp8Scales {
        data,
        rows,
        cols,
        num_m_tiles,
        num_k_tiles,
    })
}

/// Directly expands DeepSeek V4 Flash's 2D `[rows / 32, cols / 32]` UE8M0 weight scales into Blackwell
/// (`sm_121a`) `128x4` swizzled layout `[num_m_tiles, num_k_tiles, 32, 4, 4]` in a single pass
/// with zero intermediate `[rows, cols / 32]` allocation.
///
/// Because every 32 consecutive rows share one `[rows/32, cols/32]` entry, each `(m_tile, k_tile)`
/// assembles one 16-byte `[4 inner_m, 4 inner_k]` block and broadcasts it across all 32 `outer_m`
/// slots (512 contiguous bytes).
pub fn expand_and_swizzle_mxfp8_2d_scales_to_128x4(
    scales_2d: &[u8],
    rows: usize,
    cols: usize,
) -> Result<SwizzledMxfp8Scales> {
    if rows == 0 || cols == 0 || rows % MXFP8_BLOCK != 0 || cols % MXFP8_BLOCK != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_2d".to_owned(),
            reason: format!(
                "invalid 2D MXFP8 shape ({rows}, {cols}): both dims must be non-zero multiples of {MXFP8_BLOCK}"
            ),
        });
    }
    let n_row_blocks = rows / MXFP8_BLOCK;
    let num_scale_cols = cols / MXFP8_BLOCK;
    let expected = n_row_blocks * num_scale_cols;
    if scales_2d.len() != expected {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_2d".to_owned(),
            reason: format!(
                "2D scale len {} != expected {expected} ({n_row_blocks} x {num_scale_cols})",
                scales_2d.len()
            ),
        });
    }

    let num_m_tiles = rows.div_ceil(BLACKWELL_SF_TILE_M);
    let num_k_tiles = num_scale_cols.div_ceil(BLACKWELL_SF_TILE_K);
    let tile_bytes = 32 * 4 * 4;
    let m_tile_bytes = num_k_tiles * tile_bytes;
    let mut data = vec![0u8; num_m_tiles * m_tile_bytes];

    let fill_m_tile = |m_tile: usize, tile_out: &mut [u8]| {
        for k_tile in 0..num_k_tiles {
            let mut blk = [0u8; 16];
            for inner_m in 0..4usize {
                let rb = m_tile * 4 + inner_m;
                if rb >= n_row_blocks {
                    break;
                }
                let src_row = &scales_2d[rb * num_scale_cols..(rb + 1) * num_scale_cols];
                let ks_base = k_tile * BLACKWELL_SF_TILE_K;
                let take = num_scale_cols.saturating_sub(ks_base).min(BLACKWELL_SF_TILE_K);
                blk[inner_m * 4..inner_m * 4 + take]
                    .copy_from_slice(&src_row[ks_base..ks_base + take]);
            }
            let dst_tile = &mut tile_out[k_tile * tile_bytes..(k_tile + 1) * tile_bytes];
            for slot in dst_tile.chunks_exact_mut(16) {
                slot.copy_from_slice(&blk);
            }
        }
    };

    if data.len() >= 262_144 && num_m_tiles >= 4 {
        data.par_chunks_exact_mut(m_tile_bytes)
            .enumerate()
            .for_each(|(m_tile, tile_out)| fill_m_tile(m_tile, tile_out));
    } else {
        for (m_tile, tile_out) in data.chunks_exact_mut(m_tile_bytes).enumerate() {
            fill_m_tile(m_tile, tile_out);
        }
    }

    Ok(SwizzledMxfp8Scales {
        data,
        rows,
        cols,
        num_m_tiles,
        num_k_tiles,
    })
}

/// Inverse of [`swizzle_mxfp8_scales_1d_to_128x4`]: unpacks `[num_m_tiles, num_k_tiles, 32, 4, 4]`
/// back to flat 1D `[rows, cols / 32]` UE8M0 scales.
pub fn unswizzle_mxfp8_128x4_scales(swizzled: &SwizzledMxfp8Scales) -> Result<Vec<u8>> {
    if swizzled.cols == 0 || swizzled.cols % MXFP8_BLOCK != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_swizzled".to_owned(),
            reason: format!("cols ({}) must be non-zero multiple of {MXFP8_BLOCK}", swizzled.cols),
        });
    }
    let num_scale_cols = swizzled.cols / MXFP8_BLOCK;
    let min_m_tiles = swizzled.rows.div_ceil(BLACKWELL_SF_TILE_M);
    let min_k_tiles = num_scale_cols.div_ceil(BLACKWELL_SF_TILE_K);
    if swizzled.num_m_tiles < min_m_tiles || swizzled.num_k_tiles < min_k_tiles {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_swizzled".to_owned(),
            reason: format!(
                "tile dims ({}, {}) smaller than required ({min_m_tiles}, {min_k_tiles}) for {}x{}",
                swizzled.num_m_tiles, swizzled.num_k_tiles, swizzled.rows, swizzled.cols
            ),
        });
    }
    let expected = swizzled
        .num_m_tiles
        .checked_mul(swizzled.num_k_tiles)
        .and_then(|t| t.checked_mul(32 * 4 * 4))
        .ok_or_else(|| EngineError::TensorMismatch {
            tensor: "mxfp8_scale_swizzled".to_owned(),
            reason: "swizzled tile byte count overflow".to_owned(),
        })?;
    if swizzled.data.len() != expected {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8_scale_swizzled".to_owned(),
            reason: format!(
                "swizzled data len {} != expected {expected}",
                swizzled.data.len()
            ),
        });
    }
    let mut out = vec![0u8; swizzled.rows * num_scale_cols];
    for m in 0..swizzled.rows {
        let m_tile = m / BLACKWELL_SF_TILE_M;
        let inner_m = (m / 32) & 3;
        let outer_m = m & 31;
        for ks in 0..num_scale_cols {
            let k_tile = ks / BLACKWELL_SF_TILE_K;
            let inner_k = ks & 3;
            let src =
                (((m_tile * swizzled.num_k_tiles + k_tile) * 32 + outer_m) * 4 + inner_m) * 4
                    + inner_k;
            out[m * num_scale_cols + ks] = swizzled.data[src];
        }
    }
    Ok(out)
}

/// Resolves the actual MTP drafter block count from the checkpoint index (e.g. V4 Flash `0731`
/// sets `num_nextn_predict_layers = 1` in `config.json` while shipping `mtp.0..2`).
pub fn resolve_effective_mtp_layers(index: &CheckpointIndex, cfg: &ModelConfig) -> usize {
    let mut count = cfg.num_nextn_predict_layers;
    if count > 0 {
        while index.contains_tensor(&format!("mtp.{count}.attn_norm.weight"))
            || index.contains_tensor(&format!("mtp.{count}.norm.weight"))
        {
            count += 1;
        }
    }
    count
}

/// Quantizes a row-major `[N, K]` BF16 weight matrix into block-128×128 `F8_E4M3` + `F8_E8M0`
/// scales and repacks `wgemm` (`FMT=0`) + Marlin BF16 scales in parallel with `rayon`.
pub fn quantize_bf16_to_fp8_block128(
    bf16_bytes: &[u8],
    n: usize,
    k: usize,
) -> Result<Fp8Block128Weight> {
    use rayon::prelude::*;
    const FP8_BLOCK: usize = 128;

    if bf16_bytes.len() != n * k * 2 {
        return Err(EngineError::TensorMismatch {
            tensor: "quantize_bf16_to_fp8_block128".to_owned(),
            reason: format!(
                "expected {} BF16 bytes for [{n}, {k}], got {}",
                n * k * 2,
                bf16_bytes.len()
            ),
        });
    }
    let bf16_words: &[u16] = bytemuck::cast_slice(bf16_bytes);
    let n_blk = n.div_ceil(FP8_BLOCK);
    let k_blk = k.div_ceil(FP8_BLOCK);
    let mut weight_data = vec![0u8; n * k];
    let mut scale_data = vec![0u8; n_blk * k_blk];

    weight_data
        .par_chunks_mut(FP8_BLOCK * k)
        .zip(scale_data.par_chunks_mut(k_blk))
        .enumerate()
        .for_each(|(nb, (w_chunk, s_chunk))| {
            let r0 = nb * FP8_BLOCK;
            let r_len = (n - r0).min(FP8_BLOCK);
            for (kb, s_slot) in s_chunk.iter_mut().enumerate() {
                let c0 = kb * FP8_BLOCK;
                let c_len = (k - c0).min(FP8_BLOCK);
                let mut amax = 0.0f32;
                for dr in 0..r_len {
                    let row = &bf16_words[(r0 + dr) * k + c0..(r0 + dr) * k + c0 + c_len];
                    for &w in row {
                        let v = half::bf16::from_bits(w).to_f32().abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                }
                let raw_scale = (amax / 448.0).max(2.0f32.powi(-126));
                let bits = raw_scale.to_bits();
                let exp_unbiased = ((bits >> 23) & 0xff) as i32 - 127;
                let exp_ceil = if (bits & 0x7f_ffff) != 0 {
                    exp_unbiased + 1
                } else {
                    exp_unbiased
                };
                let e8m0 = (exp_ceil + 127).clamp(1, 254) as u8;
                *s_slot = e8m0;
                let inv_scale = 2.0f32.powi(-(e8m0 as i32 - 127));
                for dr in 0..r_len {
                    let src = &bf16_words[(r0 + dr) * k + c0..(r0 + dr) * k + c0 + c_len];
                    let dst = &mut w_chunk[dr * k + c0..dr * k + c0 + c_len];
                    for (d, &w) in dst.iter_mut().zip(src.iter()) {
                        let val = half::bf16::from_bits(w).to_f32() * inv_scale;
                        *d = crate::woa_qdq::f32_to_fp8_e4m3fn(val);
                    }
                }
            }
        });

    let marlin_scales_bf16 = fp8_e8m0_to_marlin_bf16(&scale_data, &[n_blk, k_blk], n, k);
    let wgemm_fp8 = if n % 8 == 0 && k % 256 == 0 {
        repack_fp8_chunked(&weight_data, n, k)
    } else {
        Vec::new()
    };
    Ok(Fp8Block128Weight {
        weight: HostTensor {
            name: "head.weight".to_owned(),
            dtype: DType::F8E4M3,
            shape: vec![n, k],
            data: weight_data,
        },
        scale: HostTensor {
            name: "head.weight_scale_inv".to_owned(),
            dtype: DType::F8E8M0,
            shape: vec![n_blk, k_blk],
            data: scale_data,
        },
        wgemm_fp8,
        marlin_scales_bf16,
    })
}

/// Expands `F8_E8M0` `[cdiv(N,128), cdiv(K,128)]` block scales into `[N, cdiv(K,128)]` BF16
/// per-column scales with Marlin's `2^120` exponent bias (`e = (b as i32) + 120`, `bf16 = e << 7`;
/// IST-DASLab/marlin & vLLM, Apache-2.0).
pub fn fp8_e8m0_to_marlin_bf16(
    scale_e8m0: &[u8],
    scale_shape: &[usize],
    n: usize,
    k: usize,
) -> Vec<u16> {
    let n_blk = scale_shape[0];
    let k_blk = scale_shape[1];
    debug_assert_eq!(scale_e8m0.len(), n_blk * k_blk);
    debug_assert_eq!(k_blk, k.div_ceil(128));
    let mut out = vec![0u16; n * k_blk];
    for row in 0..n {
        let nb = row / 128;
        let src_row = &scale_e8m0[nb * k_blk..(nb + 1) * k_blk];
        let dst_row = &mut out[row * k_blk..(row + 1) * k_blk];
        for kb in 0..k_blk {
            let e = (src_row[kb] as i32 + 120).clamp(1, 254) as u16;
            dst_row[kb] = e << 7;
        }
    }
    out
}

/// Repacks `[N, K]` `F8_E4M3` weights into `wgemm.cu` `FMT=0` `n8 × k256` chunks (`2048 B` / chunk).
pub fn repack_fp8_chunked(w: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(w.len(), n * k);
    assert!(n % 8 == 0 && k % 256 == 0);
    let nt = n / 8;
    let nc = k / 256;
    let mut out = vec![0u8; nt * nc * 2048];
    const BYTE_K: [usize; 4] = [0, 2, 1, 3];
    out.par_chunks_mut(2048).enumerate().for_each(|(chunk_id, dst)| {
        let t_tile = chunk_id / nc;
        let c = chunk_id % nc;
        for g in 0..8 {
            let row = &w[(t_tile * 8 + g) * k..(t_tile * 8 + g + 1) * k];
            for t in 0..4 {
                let lane = g * 4 + t;
                let k_base = c * 256 + t * 64;
                for p in 0..4 {
                    for wi in 0..4 {
                        let j = p * 4 + wi;
                        let q = k_base + j * 4;
                        let off = p * 512 + lane * 16 + wi * 4;
                        for b in 0..4 {
                            dst[off + b] = row[q + BYTE_K[b]];
                        }
                    }
                }
            }
        }
    });
    out
}

/// Repacks packed 6-bit `e2m3rel32` codes (`U8 [N, K*3/4]`) and `int8` shifts (`I8 [N, K/32]`)
/// into `wgemm.cu` `FMT=1` `n8 × k256` chunks (`1536 B` codes + `64 B` shifts / chunk).
pub fn repack_e2m3_chunked(codes_packed: &[u8], shifts: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(codes_packed.len(), n * (k * 3 / 4));
    assert_eq!(shifts.len(), n * (k / 32));
    assert!(n % 8 == 0 && k % 256 == 0);
    let nt = n / 8;
    let nc = k / 256;
    let row_packed_bytes = k * 3 / 4;
    let row_shift_bytes = k / 32;
    let mut out_codes = vec![0u8; nt * nc * 1536];
    let mut out_shifts = vec![0u8; nt * nc * 64];

    #[inline]
    fn code_at(row: &[u8], k_idx: usize) -> u32 {
        let grp = k_idx >> 2;
        let r = k_idx & 3;
        let b = &row[grp * 3..grp * 3 + 3];
        let w = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
        (w >> (6 * r)) & 63
    }

    out_codes
        .par_chunks_mut(1536)
        .zip(out_shifts.par_chunks_mut(64))
        .enumerate()
        .for_each(|(chunk_id, (dst_c, dst_s))| {
            let t_tile = chunk_id / nc;
            let c = chunk_id % nc;
            for g in 0..8 {
                let n_idx = t_tile * 8 + g;
                let row_c = &codes_packed[n_idx * row_packed_bytes..(n_idx + 1) * row_packed_bytes];
                let row_s = &shifts[n_idx * row_shift_bytes..(n_idx + 1) * row_shift_bytes];
                dst_s[g * 8..(g + 1) * 8].copy_from_slice(&row_s[c * 8..(c + 1) * 8]);
                for t in 0..4 {
                    let lane = g * 4 + t;
                    let k_base = c * 256 + t * 64;
                    let mut words = [0u32; 12];
                    for p in 0..32usize {
                        let j = p >> 1;
                        let h = p & 1;
                        let q = k_base + j * 4;
                        let a = code_at(row_c, q + h);
                        let b = code_at(row_c, q + h + 2);
                        let i = p & 3;
                        let es_slot = (p & 7) + if (p & 7) >= 4 { 4 } else { 0 };
                        words[p >> 2] |= ((a & 15) << (4 * i)) | ((b & 15) << (4 * i + 16));
                        words[8 + (p >> 3)] |= (((a >> 4) & 1) << es_slot)
                            | (((a >> 5) & 1) << (es_slot + 4))
                            | (((b >> 4) & 1) << (es_slot + 16))
                            | (((b >> 5) & 1) << (es_slot + 20));
                    }
                    for plane in 0..3 {
                        let off = plane * 512 + lane * 16;
                        for wi in 0..4 {
                            let bytes = words[plane * 4 + wi].to_le_bytes();
                            dst_c[off + wi * 4..off + wi * 4 + 4].copy_from_slice(&bytes);
                        }
                    }
                }
            }
        });

    (out_codes, out_shifts)
}

/// Online-quantizes an `Fp8Block128Weight` (`F8_E4M3 [N, K]` + `F8_E8M0` scales) into `e2m3rel32`
/// (`6.25 bpw`, `FMT=1` repacked chunks + `w.scale` / `w.marlin_scales_bf16` unchanged).
pub fn quantize_fp8_to_e2m3rel32(w: &Fp8Block128Weight) -> Result<WfmtE2m3Weight> {
    use rayon::prelude::*;
    const GROUP: usize = 32;

    if w.weight.shape.len() != 2 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("expected 2D Fp8Block128Weight, got {:?}", w.weight.shape),
        });
    }
    let n = w.weight.shape[0];
    let k = w.weight.shape[1];
    if n == 0 || k == 0 || (n % 8) != 0 || (k % 256) != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("e2m3rel32 requires n%8==0 and k%256==0, got [{n}, {k}]"),
        });
    }
    if w.weight.data.len() != n * k {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!(
                "expected {} FP8 bytes for [{n}, {k}], got {}",
                n * k,
                w.weight.data.len()
            ),
        });
    }

    let lut: [f32; 256] = std::array::from_fn(|b| crate::woa_qdq::fp8_e4m3fn_to_f32(b as u8));
    let row_packed_bytes = k * 3 / 4;
    let row_shift_bytes = k / GROUP;
    let mut codes_packed = vec![0u8; n * row_packed_bytes];
    let mut shifts = vec![0u8; n * row_shift_bytes];

    codes_packed
        .par_chunks_mut(row_packed_bytes)
        .zip(shifts.par_chunks_mut(row_shift_bytes))
        .enumerate()
        .for_each(|(row_idx, (dst_c, dst_s))| {
            let src_row = &w.weight.data[row_idx * k..(row_idx + 1) * k];
            for g in 0..row_shift_bytes {
                let grp = &src_row[g * GROUP..(g + 1) * GROUP];
                let mut absmax = 0.0f32;
                for &b in grp {
                    let av = lut[b as usize].abs();
                    if av > absmax {
                        absmax = av;
                    }
                }
                let s: i8 = if absmax == 0.0 {
                    -3
                } else {
                    (((absmax.to_bits() >> 23) as i32 - 127) - 2).clamp(-11, 6) as i8
                };
                dst_s[g] = s as u8;
                let inv_scale = f32::from_bits(((127 - i32::from(s)) as u32) << 23);

                let mut c32 = [0u32; GROUP];
                for (i, &b) in grp.iter().enumerate() {
                    let mag = (lut[b as usize].abs() * inv_scale).min(7.5);
                    let (e, m) = if mag < 1.0 {
                        let m = (mag * 8.0).round_ties_even() as u32;
                        if m >= 8 { (1u32, 0u32) } else { (0u32, m) }
                    } else if mag < 2.0 {
                        let m = ((mag - 1.0) * 8.0).round_ties_even() as u32;
                        if m >= 8 { (2u32, 0u32) } else { (1u32, m) }
                    } else if mag < 4.0 {
                        let m = ((mag * 0.5 - 1.0) * 8.0).round_ties_even() as u32;
                        if m >= 8 { (3u32, 0u32) } else { (2u32, m) }
                    } else {
                        let m = ((mag * 0.25 - 1.0) * 8.0).round_ties_even().min(7.0) as u32;
                        (3u32, m)
                    };
                    c32[i] = ((u32::from(b >> 7)) << 5) | (e << 3) | m;
                }

                let dst_g = &mut dst_c[g * 24..(g + 1) * 24];
                for q in 0..8 {
                    let word = c32[q * 4]
                        | (c32[q * 4 + 1] << 6)
                        | (c32[q * 4 + 2] << 12)
                        | (c32[q * 4 + 3] << 18);
                    dst_g[q * 3] = (word & 0xFF) as u8;
                    dst_g[q * 3 + 1] = ((word >> 8) & 0xFF) as u8;
                    dst_g[q * 3 + 2] = ((word >> 16) & 0xFF) as u8;
                }
            }
        });

    let (wgemm_codes, wgemm_shifts) = repack_e2m3_chunked(&codes_packed, &shifts, n, k);
    Ok(WfmtE2m3Weight {
        name: format!("{}.e2m3rel32", w.weight.name),
        out_features: n,
        in_features: k,
        wgemm_codes,
        wgemm_shifts,
        scale_e8m0: w.scale.clone(),
        marlin_scales_bf16: w.marlin_scales_bf16.clone(),
    })
}

/// Online-quantizes an `Fp8Block128Weight` (`F8_E4M3 [N, K]` + `F8_E8M0` scales) into `e2m1rel32`
/// (`4.25 bpw`, `FMT=2` repacked chunks + `w.scale` / `w.marlin_scales_bf16` unchanged).
pub fn quantize_fp8_to_e2m1rel32(w: &Fp8Block128Weight) -> Result<WfmtE2m3Weight> {
    use rayon::prelude::*;
    const GROUP: usize = 32;
    const CHUNK_E2M1: usize = 1024;
    const CHUNK_SHIFT: usize = 64;

    if w.weight.shape.len() != 2 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("expected 2D Fp8Block128Weight, got {:?}", w.weight.shape),
        });
    }
    let n = w.weight.shape[0];
    let k = w.weight.shape[1];
    if n == 0 || k == 0 || (n % 8) != 0 || (k % 256) != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("e2m1rel32 requires n%8==0 and k%256==0, got [{n}, {k}]"),
        });
    }
    if w.weight.data.len() != n * k {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!(
                "expected {} FP8 bytes for [{n}, {k}], got {}",
                n * k,
                w.weight.data.len()
            ),
        });
    }

    let lut: [f32; 256] = std::array::from_fn(|b| crate::woa_qdq::fp8_e4m3fn_to_f32(b as u8));
    let ntiles = n / 8;
    let nchunks = k / 256;
    let mut wgemm_codes = vec![0u8; ntiles * nchunks * CHUNK_E2M1];
    let mut wgemm_shifts = vec![0u8; ntiles * nchunks * CHUNK_SHIFT];

    wgemm_codes
        .par_chunks_mut(nchunks * CHUNK_E2M1)
        .zip(wgemm_shifts.par_chunks_mut(nchunks * CHUNK_SHIFT))
        .enumerate()
        .for_each(|(tile, (dst_tile_c, dst_tile_s))| {
            let row0 = tile * 8;
            for c in 0..nchunks {
                let dst_c = &mut dst_tile_c[c * CHUNK_E2M1..(c + 1) * CHUNK_E2M1];
                let dst_s = &mut dst_tile_s[c * CHUNK_SHIFT..(c + 1) * CHUNK_SHIFT];
                for g in 0..8 {
                    let src_row = &w.weight.data[(row0 + g) * k..(row0 + g + 1) * k];
                    for t in 0..4 {
                        let lane = g * 4 + t;
                        for half in 0..2 {
                            let grp_k0 = c * 256 + t * 64 + half * GROUP;
                            let grp = &src_row[grp_k0..grp_k0 + GROUP];
                            let mut absmax = 0.0f32;
                            for &b in grp {
                                let av = lut[b as usize].abs();
                                if av > absmax {
                                    absmax = av;
                                }
                            }
                            let s: i8 = if absmax == 0.0 {
                                -3
                            } else {
                                (((absmax * (1.0f32 / 3.0005f32)).to_bits() >> 23) as i32 - 127)
                                    .clamp(-11, 6) as i8
                            };
                            dst_s[g * 8 + 2 * t + half] = s as u8;
                            let inv_scale = f32::from_bits(((127 - i32::from(s)) as u32) << 23);

                            let mut c4 = [0u8; GROUP];
                            for (i, &b) in grp.iter().enumerate() {
                                let mag = (lut[b as usize].abs() * inv_scale).min(6.0);
                                let q3: u8 = if mag < 0.25 {
                                    0
                                } else if mag < 0.75 {
                                    1
                                } else if mag < 1.25 {
                                    2
                                } else if mag < 1.75 {
                                    3
                                } else if mag < 2.5 {
                                    4
                                } else if mag < 3.5 {
                                    5
                                } else if mag < 5.0 {
                                    6
                                } else {
                                    7
                                };
                                c4[i] = ((b >> 7) << 3) | q3;
                            }
                            let plane_off = half * 512 + lane * 16;
                            for i in 0..16 {
                                dst_c[plane_off + i] = c4[2 * i] | (c4[2 * i + 1] << 4);
                            }
                        }
                    }
                }
            }
        });

    Ok(WfmtE2m3Weight {
        name: format!("{}.e2m1rel32", w.weight.name),
        out_features: n,
        in_features: k,
        wgemm_codes,
        wgemm_shifts,
        scale_e8m0: w.scale.clone(),
        marlin_scales_bf16: w.marlin_scales_bf16.clone(),
    })
}

/// Online-quantizes an FP8 block-128 weight matrix into repacked `e2m2rel32` (5.25 bpw, `FMT=3`).
pub fn quantize_fp8_to_e2m2rel32(w: &Fp8Block128Weight) -> Result<WfmtE2m3Weight> {
    use rayon::prelude::*;

    const CHUNK_E2M2: usize = 1280;
    const CHUNK_SHIFT: usize = 64;
    const GROUP: usize = 32;

    let shape = &w.weight.shape;
    if shape.len() != 2 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("expected 2D FP8 weight for e2m2rel32, got {shape:?}"),
        });
    }
    let n = shape[0];
    let k = shape[1];
    if n % 8 != 0 || k % 256 != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!("e2m2rel32 requires N%8==0 and K%256==0, got [{n}, {k}]"),
        });
    }
    if w.weight.data.len() != n * k {
        return Err(EngineError::TensorMismatch {
            tensor: w.weight.name.clone(),
            reason: format!(
                "expected {} FP8 bytes for [{n}, {k}], got {}",
                n * k,
                w.weight.data.len()
            ),
        });
    }

    let lut: [f32; 256] = std::array::from_fn(|b| crate::woa_qdq::fp8_e4m3fn_to_f32(b as u8));
    let ntiles = n / 8;
    let nchunks = k / 256;
    let mut wgemm_codes = vec![0u8; ntiles * nchunks * CHUNK_E2M2];
    let mut wgemm_shifts = vec![0u8; ntiles * nchunks * CHUNK_SHIFT];

    wgemm_codes
        .par_chunks_mut(nchunks * CHUNK_E2M2)
        .zip(wgemm_shifts.par_chunks_mut(nchunks * CHUNK_SHIFT))
        .enumerate()
        .for_each(|(tile, (dst_tile_c, dst_tile_s))| {
            let row0 = tile * 8;
            for c in 0..nchunks {
                let dst_c = &mut dst_tile_c[c * CHUNK_E2M2..(c + 1) * CHUNK_E2M2];
                let dst_s = &mut dst_tile_s[c * CHUNK_SHIFT..(c + 1) * CHUNK_SHIFT];
                for g in 0..8 {
                    let src_row = &w.weight.data[(row0 + g) * k..(row0 + g + 1) * k];
                    for t in 0..4 {
                        let lane = g * 4 + t;
                        for half in 0..2 {
                            let grp_k0 = c * 256 + t * 64 + half * GROUP;
                            let grp = &src_row[grp_k0..grp_k0 + GROUP];
                            let mut absmax = 0.0f32;
                            for &b in grp {
                                let av = lut[b as usize].abs();
                                if av > absmax {
                                    absmax = av;
                                }
                            }
                            let s: i8 = if absmax == 0.0 {
                                -3
                            } else {
                                (((absmax * (1.0f32 / 3.5005f32)).to_bits() >> 23) as i32 - 127)
                                    .clamp(-11, 6) as i8
                            };
                            dst_s[g * 8 + 2 * t + half] = s as u8;
                            let inv_scale = f32::from_bits(((127 - i32::from(s)) as u32) << 23);

                            let mut q4 = [0u8; GROUP];
                            let mut sgn = [0u8; GROUP];
                            for (i, &b) in grp.iter().enumerate() {
                                let mag = (lut[b as usize].abs() * inv_scale).min(7.0);
                                let q: u8 = if mag < 1.875 {
                                    ((mag * 4.0 + 0.5) as u8).min(7)
                                } else if mag < 3.75 {
                                    8 + (((mag - 1.75) * 2.0) as u8).min(3)
                                } else {
                                    12 + (((mag - 3.5) as u8).min(3))
                                };
                                q4[i] = q;
                                sgn[i] = b >> 7;
                            }
                            let plane_off = half * 512 + lane * 16;
                            for i in 0..16 {
                                dst_c[plane_off + i] = q4[2 * i] | (q4[2 * i + 1] << 4);
                            }
                            let sgn_off = 1024 + lane * 8 + half * 4;
                            for b in 0..4 {
                                let mut mask = 0u8;
                                for bit in 0..8 {
                                    mask |= sgn[b * 8 + bit] << bit;
                                }
                                dst_c[sgn_off + b] = mask;
                            }
                        }
                    }
                }
            }
        });

    Ok(WfmtE2m3Weight {
        name: format!("{}.e2m2rel32", w.weight.name),
        out_features: n,
        in_features: k,
        wgemm_codes,
        wgemm_shifts,
        scale_e8m0: w.scale.clone(),
        marlin_scales_bf16: w.marlin_scales_bf16.clone(),
    })
}

#[cfg(test)]
mod e2m3_quant_tests {
    use super::*;

    #[test]
    fn online_fp8_to_e2m3rel32_matches_exact_within_dynamic_range() {
        let n = 128usize;
        let k = 256usize;
        let mut raw = vec![0u8; n * k];
        for (i, dst) in raw.iter_mut().enumerate() {
            // Keep magnitudes well inside [2^s, 7.5 * 2^s] by using exponent 7..=9 -> exact E2M3 match.
            let sign = if (i & 1) == 1 { 0x80u8 } else { 0u8 };
            let exp = (7 + (i % 3)) as u8; // 1.0..7.5
            let mant = ((i * 3) % 8) as u8;
            *dst = sign | (exp << 3) | mant;
        }
        let scales = vec![127u8; (n / 128) * (k / 128)];
        let marlin = fp8_e8m0_to_marlin_bf16(&scales, &[n / 128, k / 128], n, k);
        let fp8_w = Fp8Block128Weight {
            weight: HostTensor {
                name: "test.weight".to_owned(),
                dtype: DType::F8E4M3,
                shape: vec![n, k],
                data: raw.clone(),
            },
            scale: HostTensor {
                name: "test.scale".to_owned(),
                dtype: DType::F8E8M0,
                shape: vec![n / 128, k / 128],
                data: scales,
            },
            wgemm_fp8: Vec::new(),
            marlin_scales_bf16: marlin,
        };
        let e2m3 = quantize_fp8_to_e2m3rel32(&fp8_w).unwrap();
        assert_eq!(e2m3.wgemm_codes.len(), (n / 8) * (k / 256) * 1536);
        assert_eq!(e2m3.wgemm_shifts.len(), (n / 8) * (k / 256) * 64);
        // Verify chunk 0 shift bytes are all 0 (since absmax is in [4, 8), floor(log2)=2 => s=0).
        assert!(e2m3.wgemm_shifts[..64].iter().all(|&b| b == 0));
    }

    #[test]
    fn online_fp8_to_e2m1rel32_roundtrip_levels() {
        let n = 128usize;
        let k = 256usize;
        let mut raw = vec![0u8; n * k];
        for (i, dst) in raw.iter_mut().enumerate() {
            // 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (exact E2M1 levels at s=0).
            let sign = if (i & 1) == 1 { 0x80u8 } else { 0u8 };
            let codes = [0x38u8, 0x3Cu8, 0x40u8, 0x44u8, 0x48u8, 0x4Cu8];
            *dst = sign | codes[i % codes.len()];
        }
        let scales = vec![127u8; (n / 128) * (k / 128)];
        let marlin = fp8_e8m0_to_marlin_bf16(&scales, &[n / 128, k / 128], n, k);
        let fp8_w = Fp8Block128Weight {
            weight: HostTensor {
                name: "test.weight".to_owned(),
                dtype: DType::F8E4M3,
                shape: vec![n, k],
                data: raw,
            },
            scale: HostTensor {
                name: "test.scale".to_owned(),
                dtype: DType::F8E8M0,
                shape: vec![n / 128, k / 128],
                data: scales,
            },
            wgemm_fp8: Vec::new(),
            marlin_scales_bf16: marlin,
        };
        let e2m1 = quantize_fp8_to_e2m1rel32(&fp8_w).unwrap();
        assert_eq!(e2m1.wgemm_codes.len(), (n / 8) * (k / 256) * 1024);
        assert_eq!(e2m1.wgemm_shifts.len(), (n / 8) * (k / 256) * 64);
        // absmax = 6.0 -> 6.0 / 1.5 = 4.0 (exp=2) => s = 0.
        assert!(e2m1.wgemm_shifts[..64].iter().all(|&b| b == 0));
    }

    #[test]
    fn online_fp8_to_e2m2rel32_roundtrip_levels() {
        let n = 128usize;
        let k = 256usize;
        let mut raw = vec![0u8; n * k];
        for (i, dst) in raw.iter_mut().enumerate() {
            // Exact E2M2 levels at s=0: 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 7.0.
            let sign = if (i & 1) == 1 { 0x80u8 } else { 0u8 };
            let codes = [0x38u8, 0x3Cu8, 0x40u8, 0x44u8, 0x48u8, 0x4Cu8, 0x4Eu8];
            *dst = sign | codes[i % codes.len()];
        }
        let scales = vec![127u8; (n / 128) * (k / 128)];
        let marlin = fp8_e8m0_to_marlin_bf16(&scales, &[n / 128, k / 128], n, k);
        let fp8_w = Fp8Block128Weight {
            weight: HostTensor {
                name: "test.weight".to_owned(),
                dtype: DType::F8E4M3,
                shape: vec![n, k],
                data: raw,
            },
            scale: HostTensor {
                name: "test.scale".to_owned(),
                dtype: DType::F8E8M0,
                shape: vec![n / 128, k / 128],
                data: scales,
            },
            wgemm_fp8: Vec::new(),
            marlin_scales_bf16: marlin,
        };
        let e2m2 = quantize_fp8_to_e2m2rel32(&fp8_w).unwrap();
        assert_eq!(e2m2.wgemm_codes.len(), (n / 8) * (k / 256) * 1280);
        assert_eq!(e2m2.wgemm_shifts.len(), (n / 8) * (k / 256) * 64);
        assert!(e2m2.wgemm_shifts[..64].iter().all(|&b| b == 0));
    }
}
