// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::io_direct::{
    env_direct_io_enabled, env_double_buffer_bytes, env_double_buffer_enabled, AlignedBuffer,
    DirectReadFile, DoubleBufferedDirectReader, DEFAULT_BOUNCE_BYTES, DIRECT_ALIGN,
    DOUBLE_BUFFER_MIN_READ_BYTES,
};
use crate::TensorLocation;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use dsv4_core::{DType, EngineError, Result};

/// Safetensors specification header size limit (100 MB).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

/// Default index filename for sharded checkpoints.
pub const INDEX_FILENAME: &str = "model.safetensors.index.json";

/// Single-shard checkpoint filename fallback.
pub const SINGLE_SHARD_FILENAME: &str = "model.safetensors";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsEntry {
    pub data_offset: u64,
    pub byte_len: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct SafetensorsHeader {
    pub file: PathBuf,
    pub file_size: u64,
    pub header_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorsEntry>,
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Deserialize)]
struct RawIndexJson {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

/// Parses and validates a single safetensors binary header without reading tensor data.
pub fn parse_safetensors_header(path: &Path) -> Result<SafetensorsHeader> {
    let mut file = File::open(path).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    // Disable speculative OS readahead on shard headers so scanning headers across
    // many shards never pulls tensor payloads into GB10 page cache.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
    }
    let file_size = file
        .metadata()
        .map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?
        .len();
    if file_size < 8 {
        return Err(EngineError::Io {
            path: path.display().to_string(),
            reason: format!("safetensors file truncated ({file_size} bytes < 8)"),
        });
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    let header_len = u64::from_le_bytes(len_buf);
    let max_allowed = MAX_SAFETENSORS_HEADER_BYTES.min(file_size - 8);
    if header_len == 0 || header_len > max_allowed {
        return Err(EngineError::Io {
            path: path.display().to_string(),
            reason: format!(
                "invalid safetensors header length {header_len} for file of {file_size} bytes"
            ),
        });
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    drop(file);

    let raw_map: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header_bytes).map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: format!("invalid safetensors JSON header: {e}"),
        })?;

    let data_base = 8u64 + header_len;
    let data_total = file_size - data_base;

    let mut metadata = BTreeMap::new();
    let mut parsed_ranges: Vec<(u64, u64, String, DType, Vec<usize>)> =
        Vec::with_capacity(raw_map.len());

    for (name, val) in raw_map {
        if name == "__metadata__" {
            if let Some(obj) = val.as_object() {
                for (k, v) in obj {
                    let s = v
                        .as_str()
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| v.to_string());
                    metadata.insert(k.clone(), s);
                }
            }
            continue;
        }
        let info: RawTensorInfo = serde_json::from_value(val).map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: format!("invalid tensor header entry {name:?}: {e}"),
        })?;
        let dtype = DType::from_safetensors_tag(&info.dtype)?;
        let [start, end] = info.data_offsets;
        if start > end || end > data_total {
            return Err(EngineError::Io {
                path: path.display().to_string(),
                reason: format!(
                    "tensor {name:?} offsets [{start}, {end}) outside data section (0..{data_total})"
                ),
            });
        }
        let numel = info
            .shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| EngineError::TensorMismatch {
                tensor: name.clone(),
                reason: "element count overflow in safetensors header".to_owned(),
            })?;
        let expected_bytes = numel
            .checked_mul(dtype.byte_size() as u64)
            .ok_or_else(|| EngineError::TensorMismatch {
                tensor: name.clone(),
                reason: "byte size overflow in safetensors header".to_owned(),
            })?;
        let actual_bytes = end - start;
        if actual_bytes != expected_bytes {
            return Err(EngineError::TensorMismatch {
                tensor: name.clone(),
                reason: format!(
                    "header byte span {actual_bytes} != shape {:?} * {} ({expected_bytes})",
                    info.shape, dtype
                ),
            });
        }
        parsed_ranges.push((start, end, name, dtype, info.shape));
    }

    parsed_ranges.sort_by_key(|(start, end, ..)| (*start, *end));
    let mut prev_end = 0u64;
    let mut tensors = BTreeMap::new();
    for (start, end, name, dtype, shape) in parsed_ranges {
        if start < prev_end {
            return Err(EngineError::Io {
                path: path.display().to_string(),
                reason: format!(
                    "overlapping safetensors data offsets for {name:?}: start={start} < prev_end={prev_end}"
                ),
            });
        }
        prev_end = end;
        tensors.insert(
            name,
            SafetensorsEntry {
                data_offset: data_base + start,
                byte_len: end - start,
                dtype,
                shape,
            },
        );
    }

    Ok(SafetensorsHeader {
        file: path.to_path_buf(),
        file_size,
        header_len,
        metadata,
        tensors,
    })
}

/// Convenience helper for reading an exact tensor byte slice from a single safetensors file via
/// `O_DIRECT` (double-buffered for large tensors, with clean buffered + `POSIX_FADV_DONTNEED`
/// fallback on non-`O_DIRECT` filesystems).
pub fn read_tensor_bytes_from_file(path: &Path, loc: &TensorLocation) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; loc.byte_len as usize];
    if buf.is_empty() {
        return Ok(buf);
    }
    let file = DirectReadFile::open(path, env_direct_io_enabled(), false)?;
    let db_budget = env_double_buffer_bytes();
    if env_double_buffer_enabled()
        && db_budget >= 2 * DIRECT_ALIGN
        && buf.len() >= DOUBLE_BUFFER_MIN_READ_BYTES.min(db_budget)
    {
        let max_slot = (db_budget / 2) / DIRECT_ALIGN * DIRECT_ALIGN;
        let slot = if buf.len() >= db_budget {
            max_slot
        } else {
            ((buf.len() / 4).max(DIRECT_ALIGN).min(max_slot) / DIRECT_ALIGN).max(1) * DIRECT_ALIGN
        };
        let mut reader = DoubleBufferedDirectReader::new(slot * 2)?;
        reader.read_exact_at(&file, loc.data_offset, &mut buf)?;
    } else {
        let bounce_len = DEFAULT_BOUNCE_BYTES
            .min(buf.len().saturating_add(2 * DIRECT_ALIGN))
            .max(DIRECT_ALIGN);
        let mut bounce = AlignedBuffer::new(bounce_len)?;
        file.read_exact_at(loc.data_offset, &mut buf, &mut bounce)?;
    }
    Ok(buf)
}

/// Parsed safetensors index (`model.safetensors.index.json`) + lazily/eagerly cached per-shard headers.
#[derive(Debug, Default)]
pub struct CheckpointIndex {
    pub model_dir: PathBuf,
    pub weight_map: BTreeMap<String, PathBuf>,
    headers: RwLock<BTreeMap<PathBuf, SafetensorsHeader>>,
    index_metadata: BTreeMap<String, serde_json::Value>,
    skipped_shards: BTreeMap<PathBuf, String>,
}

impl CheckpointIndex {
    /// Opens a checkpoint directory containing `model.safetensors.index.json` or a standalone
    /// `model.safetensors` file.
    ///
    /// Strictly validates every shard referenced by `model.safetensors.index.json` in parallel:
    /// any missing or truncated/corrupt shard fails loudly with an I/O error. For explicit partial
    /// checkpoint inspection workflows, use [`CheckpointIndex::open_allowing_partial`].
    pub fn open(model_dir: &Path) -> Result<Self> {
        Self::open_impl(model_dir, false)
    }

    /// Opens a checkpoint directory while tolerating missing or truncated shards for partial
    /// checkpoint inspection.
    ///
    /// Skipped shards are recorded in [`CheckpointIndex::skipped_shards`] /
    /// [`CheckpointIndex::skipped_shard_names`] so callers can log a loud warning; attempting to
    /// `locate_tensor` inside a skipped shard still fails loudly with the underlying shard error.
    pub fn open_allowing_partial(model_dir: &Path) -> Result<Self> {
        Self::open_impl(model_dir, true)
    }

    fn open_impl(model_dir: &Path, allow_partial: bool) -> Result<Self> {
        if !model_dir.is_dir() {
            return Err(EngineError::Io {
                path: model_dir.display().to_string(),
                reason: "model_dir is not an existing directory".to_owned(),
            });
        }

        let index_path = model_dir.join(INDEX_FILENAME);
        if index_path.is_file() {
            let raw = std::fs::read_to_string(&index_path).map_err(|e| EngineError::Io {
                path: index_path.display().to_string(),
                reason: e.to_string(),
            })?;
            let parsed: RawIndexJson =
                serde_json::from_str(&raw).map_err(|e| EngineError::Io {
                    path: index_path.display().to_string(),
                    reason: format!("invalid {INDEX_FILENAME}: {e}"),
                })?;

            let mut weight_map = BTreeMap::new();
            let mut unique_shards = BTreeSet::new();
            for (tensor_name, rel_file) in parsed.weight_map {
                let full_path = if Path::new(&rel_file).is_absolute() {
                    PathBuf::from(rel_file)
                } else {
                    model_dir.join(rel_file)
                };
                unique_shards.insert(full_path.clone());
                weight_map.insert(tensor_name, full_path);
            }

            let shard_list: Vec<PathBuf> = unique_shards.into_iter().collect();
            use rayon::prelude::*;
            let outcomes: Vec<(PathBuf, Result<SafetensorsHeader>)> = shard_list
                .into_par_iter()
                .map(|p| {
                    let res = if !p.is_file() {
                        Err(EngineError::Io {
                            path: p.display().to_string(),
                            reason: "shard file is missing on disk".to_owned(),
                        })
                    } else {
                        parse_safetensors_header(&p)
                    };
                    (p, res)
                })
                .collect();

            let mut header_map = BTreeMap::new();
            let mut skipped_shards = BTreeMap::new();
            for (path, outcome) in outcomes {
                match outcome {
                    Ok(header) => {
                        header_map.insert(path, header);
                    }
                    Err(err) if allow_partial => {
                        skipped_shards.insert(path, err.to_string());
                    }
                    Err(err) => {
                        return Err(err);
                    }
                }
            }

            return Ok(Self {
                model_dir: model_dir.to_path_buf(),
                weight_map,
                headers: RwLock::new(header_map),
                index_metadata: parsed.metadata,
                skipped_shards,
            });
        }

        // Single-shard fallback (`model.safetensors`).
        let single_path = model_dir.join(SINGLE_SHARD_FILENAME);
        if single_path.is_file() {
            let header = parse_safetensors_header(&single_path)?;
            let mut weight_map = BTreeMap::new();
            for name in header.tensors.keys() {
                weight_map.insert(name.clone(), single_path.clone());
            }
            let mut header_map = BTreeMap::new();
            header_map.insert(single_path, header);
            return Ok(Self {
                model_dir: model_dir.to_path_buf(),
                weight_map,
                headers: RwLock::new(header_map),
                index_metadata: BTreeMap::new(),
                skipped_shards: BTreeMap::new(),
            });
        }

        Err(EngineError::Io {
            path: index_path.display().to_string(),
            reason: format!(
                "neither {INDEX_FILENAME} nor {SINGLE_SHARD_FILENAME} found in {}",
                model_dir.display()
            ),
        })
    }

    /// Returns the absolute file path, byte offset, byte length, dtype, and shape for `name`.
    pub fn locate_tensor(&self, name: &str) -> Result<TensorLocation> {
        let shard_path = self
            .weight_map
            .get(name)
            .ok_or_else(|| EngineError::MissingField {
                field: format!("tensor {name:?} in checkpoint {}", self.model_dir.display()),
            })?;

        if let Some(entry) = self.lookup_cached_entry(shard_path, name) {
            return Ok(TensorLocation {
                file: shard_path.clone(),
                data_offset: entry.data_offset,
                byte_len: entry.byte_len,
                dtype: entry.dtype,
                shape: entry.shape,
            });
        }

        let header = parse_safetensors_header(shard_path)?;
        let entry = header
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EngineError::TensorMismatch {
                tensor: name.to_owned(),
                reason: format!(
                    "listed in index for {} but absent from safetensors header",
                    shard_path.display()
                ),
            })?;
        if let Ok(mut guard) = self.headers.write() {
            guard.insert(shard_path.clone(), header);
        }

        Ok(TensorLocation {
            file: shard_path.clone(),
            data_offset: entry.data_offset,
            byte_len: entry.byte_len,
            dtype: entry.dtype,
            shape: entry.shape,
        })
    }

    fn lookup_cached_entry(&self, shard_path: &Path, name: &str) -> Option<SafetensorsEntry> {
        let guard = self.headers.read().ok()?;
        guard.get(shard_path)?.tensors.get(name).cloned()
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    /// Returns true iff `name` is in the index AND its shard header was parsed cleanly (not skipped).
    pub fn is_tensor_available(&self, name: &str) -> bool {
        let Some(shard_path) = self.weight_map.get(name) else {
            return false;
        };
        if self.skipped_shards.contains_key(shard_path) {
            return false;
        }
        self.lookup_cached_entry(shard_path, name).is_some()
    }

    /// Missing or truncated shards skipped when opened with [`CheckpointIndex::open_allowing_partial`].
    pub fn skipped_shards(&self) -> &BTreeMap<PathBuf, String> {
        &self.skipped_shards
    }

    /// Sorted basenames of all skipped shards (convenient for loud startup warnings).
    pub fn skipped_shard_names(&self) -> Vec<String> {
        self.skipped_shards
            .keys()
            .map(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.display().to_string())
            })
            .collect()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(String::as_str)
    }

    pub fn unique_shards(&self) -> Vec<PathBuf> {
        let set: BTreeSet<&PathBuf> = self.weight_map.values().collect();
        set.into_iter().cloned().collect()
    }

    pub fn index_metadata(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.index_metadata
    }

    pub fn shard_header(&self, shard_path: &Path) -> Result<SafetensorsHeader> {
        if let Ok(guard) = self.headers.read() {
            if let Some(h) = guard.get(shard_path) {
                return Ok(h.clone());
            }
        }
        let h = parse_safetensors_header(shard_path)?;
        if let Ok(mut guard) = self.headers.write() {
            guard.insert(shard_path.to_path_buf(), h.clone());
        }
        Ok(h)
    }
}
