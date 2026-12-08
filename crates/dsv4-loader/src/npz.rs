// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Parsed NumPy `.npy` array payload (`f64` or `f32`, C-contiguous).
#[derive(Debug, Clone, PartialEq)]
pub struct NpyArrayF64 {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// Calibrated DSpark confidence feature head loaded from `dspark_conf_feat_head.npz` (`w.npy`: `(5, 4) f64`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfFeatHead {
    pub weights: [[f64; 4]; 5],
}

impl ConfFeatHead {
    /// Loads `dspark_conf_feat_head.npz` from `model_dir` (or direct `.npz` file path).
    pub fn load_from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = if model_dir.is_file() {
            model_dir.to_path_buf()
        } else {
            model_dir.join("dspark_conf_feat_head.npz")
        };
        let arrays = load_npz_f64(&path)?;
        let arr = arrays
            .get("w")
            .or_else(|| arrays.get("w.npy"))
            .or_else(|| arrays.values().next())
            .ok_or_else(|| EngineError::Io {
                path: path.display().to_string(),
                reason: "dspark_conf_feat_head.npz contains no arrays".to_owned(),
            })?;
        if arr.shape != [5, 4] || arr.data.len() != 20 {
            return Err(EngineError::TensorMismatch {
                tensor: "dspark_conf_feat_head.npz:w".to_owned(),
                reason: format!("expected shape [5, 4] (20 f64s), got {:?}", arr.shape),
            });
        }
        let mut weights = [[0.0f64; 4]; 5];
        for r in 0..5 {
            for c in 0..4 {
                weights[r][c] = arr.data[r * 4 + c];
            }
        }
        Ok(Self { weights })
    }
}

/// Loads all `.npy` arrays inside a `.npz` archive as `NpyArrayF64` (keyed without the `.npy` suffix).
///
/// Entries are read strictly into memory via `zip::ZipArchive::by_index` and `entry.read_to_end`
/// with `deflate` only; archive entries are never extracted to the filesystem, so `zip`
/// filesystem-extraction and path-traversal advisories do not apply.
pub fn load_npz_f64(path: &Path) -> Result<BTreeMap<String, NpyArrayF64>> {
    let file = File::open(path).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: format!("invalid npz zip archive: {e}"),
    })?;

    let mut out = BTreeMap::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| EngineError::Io {
            path: path.display().to_string(),
            reason: format!("failed reading npz entry #{i}: {e}"),
        })?;
        let name = entry.name().to_owned();
        if !name.ends_with(".npy") {
            continue;
        }
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut bytes).map_err(|e| EngineError::Io {
            path: format!("{}:{name}", path.display()),
            reason: e.to_string(),
        })?;
        let arr = parse_npy_f64(&bytes, &format!("{}:{name}", path.display()))?;
        let stem = name.strip_suffix(".npy").unwrap_or(&name).to_owned();
        out.insert(stem, arr);
    }
    Ok(out)
}

/// Parses a single NumPy `.npy` (v1.0 / v2.0 / v3.0) byte buffer of `<f8` or `<f4` into `NpyArrayF64`.
pub fn parse_npy_f64(bytes: &[u8], label: &str) -> Result<NpyArrayF64> {
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        return Err(EngineError::Io {
            path: label.to_owned(),
            reason: "missing \\x93NUMPY magic header".to_owned(),
        });
    }
    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => {
            let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (hl, 10usize)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(EngineError::Io {
                    path: label.to_owned(),
                    reason: "truncated npy v2/v3 header".to_owned(),
                });
            }
            let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (hl, 12usize)
        }
        other => {
            return Err(EngineError::Io {
                path: label.to_owned(),
                reason: format!("unsupported npy format version {other}.{}", bytes[7]),
            });
        }
    };
    let data_start = header_start + header_len;
    if data_start > bytes.len() {
        return Err(EngineError::Io {
            path: label.to_owned(),
            reason: format!(
                "npy header length {header_len} exceeds buffer size {}",
                bytes.len()
            ),
        });
    }
    let header_str = std::str::from_utf8(&bytes[header_start..data_start]).map_err(|e| {
        EngineError::Io {
            path: label.to_owned(),
            reason: format!("non-UTF8 npy header: {e}"),
        }
    })?;

    let descr = extract_quoted_field(header_str, "descr").ok_or_else(|| EngineError::Io {
        path: label.to_owned(),
        reason: format!("missing 'descr' in npy header: {header_str}"),
    })?;
    let fortran_order = extract_bool_field(header_str, "fortran_order").unwrap_or(false);
    if fortran_order {
        return Err(EngineError::TensorMismatch {
            tensor: label.to_owned(),
            reason: "fortran_order=True npy arrays are not supported".to_owned(),
        });
    }
    let shape = extract_shape_field(header_str).ok_or_else(|| EngineError::Io {
        path: label.to_owned(),
        reason: format!("missing or invalid 'shape' in npy header: {header_str}"),
    })?;

    let numel = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| EngineError::TensorMismatch {
            tensor: label.to_owned(),
            reason: "npy shape element overflow".to_owned(),
        })
    })?;

    let payload = &bytes[data_start..];
    let data = match descr.as_str() {
        "<f8" | "f8" => {
            let expected = numel * 8;
            if payload.len() != expected {
                return Err(EngineError::TensorMismatch {
                    tensor: label.to_owned(),
                    reason: format!("expected {expected} bytes for <f8, got {}", payload.len()),
                });
            }
            payload
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }
        "<f4" | "f4" => {
            let expected = numel * 4;
            if payload.len() != expected {
                return Err(EngineError::TensorMismatch {
                    tensor: label.to_owned(),
                    reason: format!("expected {expected} bytes for <f4, got {}", payload.len()),
                });
            }
            payload
                .chunks_exact(4)
                .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))
                .collect()
        }
        other => {
            return Err(EngineError::TensorMismatch {
                tensor: label.to_owned(),
                reason: format!("unsupported npy dtype {other:?} (expected <f8 or <f4)"),
            });
        }
    };

    Ok(NpyArrayF64 { shape, data })
}

fn extract_quoted_field(header: &str, key: &str) -> Option<String> {
    let needle = format!("'{key}'");
    let alt = format!("\"{key}\"");
    let pos = header.find(&needle).or_else(|| header.find(&alt))?;
    let after_key = &header[pos + key.len() + 2..];
    let colon = after_key.find(':')?;
    let rest = after_key[colon + 1..].trim_start();
    let quote = rest.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_owned())
}

fn extract_bool_field(header: &str, key: &str) -> Option<bool> {
    let needle = format!("'{key}'");
    let alt = format!("\"{key}\"");
    let pos = header.find(&needle).or_else(|| header.find(&alt))?;
    let after_key = &header[pos + key.len() + 2..];
    let colon = after_key.find(':')?;
    let rest = after_key[colon + 1..].trim_start();
    if rest.starts_with("True") {
        Some(true)
    } else if rest.starts_with("False") {
        Some(false)
    } else {
        None
    }
}

fn extract_shape_field(header: &str) -> Option<Vec<usize>> {
    let pos = header.find("'shape'").or_else(|| header.find("\"shape\""))?;
    let after = &header[pos + 7..];
    let lparen = after.find('(')?;
    let rparen = after[lparen + 1..].find(')')?;
    let inside = after[lparen + 1..lparen + 1 + rparen].trim();
    if inside.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        dims.push(trimmed.parse::<usize>().ok()?);
    }
    Some(dims)
}
