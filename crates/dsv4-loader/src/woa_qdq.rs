// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use half::bf16;
use rayon::prelude::*;

/// Maximum finite magnitude representable in IEEE-style FP8 E4M3FN (`0x7E` = `448.0`).
pub const FP8_E4M3FN_MAX: f32 = 448.0;

/// Converts an `f32` value to FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa, no Inf, NaN=`x1111111`),
/// using round-to-nearest-even and saturating finite inputs at `±448.0` (matching CUDA/PTX
/// `cvt.rn.satfinite.e4m3x2.f32`).
#[inline]
pub fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;

    // NaN -> quiet FP8 NaN preserving sign; Inf saturates to ±448.0 (satfinite semantics).
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F;
    }
    let ax = f32::from_bits(abs_bits);
    if ax >= FP8_E4M3FN_MAX {
        return sign | 0x7E;
    }
    if ax == 0.0 {
        return sign;
    }

    // Normal FP8 E4M3FN range starts at 2^-6 = 0.015625 (biased fp32 exp = 121).
    // Subnormal FP8 E4M3FN step is 2^-9 (mantissa 1..=7 -> 1/512 .. 7/512).
    let fp32_exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let fp32_mant = abs_bits & 0x007F_FFFF;

    if fp32_exp < -6 {
        // Subnormal (or underflow to 0). Shift significand so LSB corresponds to 2^-9.
        let full_sig: u32 = if fp32_exp == -127 {
            0
        } else {
            (1u32 << 23) | fp32_mant
        };
        let shift = (-9 - fp32_exp) + 23; // >= 21
        if shift >= 31 {
            return sign;
        }
        let shift_u = shift as u32;
        let q = full_sig >> shift_u;
        let rem = full_sig & ((1u32 << shift_u) - 1);
        let half = 1u32 << (shift_u - 1);
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        if rounded >= 8 {
            // Rounds up into smallest normal (exp=1, mant=0 -> 2^-6).
            return sign | 0x08;
        }
        return sign | (rounded as u8);
    }

    // Normal FP8 E4M3FN: keep top 3 of 23 mantissa bits (shift 20) with round-to-nearest-even.
    let q = fp32_mant >> 20;
    let rem = fp32_mant & 0x000F_FFFF;
    let half = 0x0008_0000;
    let mut mant = if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    let mut e4 = (fp32_exp + 7) as u32;
    if mant == 8 {
        mant = 0;
        e4 += 1;
    }
    if e4 > 15 || (e4 == 15 && mant >= 7) {
        // Clamp to 448.0 (`exp=15, mant=6 -> 0x7E`), never emit NaN from finite input.
        return sign | 0x7E;
    }
    sign | (((e4 as u8) << 3) | (mant as u8))
}

/// Converts a single FP8 E4M3FN byte to `f32`.
#[inline]
pub fn fp8_e4m3fn_to_f32(raw: u8) -> f32 {
    let sign = (raw & 0x80) != 0;
    let exp = (raw >> 3) & 0x0F;
    let mant = raw & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0 / 512.0) // mant * 2^-9
    } else {
        let f_exp = (exp as i32 - 7 + 127) as u32;
        let f_mant = (mant as u32) << 20;
        f32::from_bits((f_exp << 23) | f_mant)
    };
    if sign { -val } else { val }
}

/// Converts a raw UE8M0 scale byte to `f32` (`(scale << 23)` bitcast).
#[inline]
pub fn ue8m0_to_f32(scale: u8) -> f32 {
    f32::from_bits((scale as u32) << 23)
}

/// Dequantizes one row of block-32 MXFP8 (`F8_E4M3` data + `F8_E8M0` scales) into `f32`.
pub fn dequant_mxfp8_row_to_f32(weights: &[u8], scales: &[u8]) -> Result<Vec<f32>> {
    if weights.len() != scales.len() * 32 {
        return Err(EngineError::TensorMismatch {
            tensor: "mxfp8".to_owned(),
            reason: format!(
                "weight len {} != scales len {} * 32",
                weights.len(),
                scales.len()
            ),
        });
    }
    let mut out = vec![0.0f32; weights.len()];
    for (g, (&sc, w_blk)) in scales.iter().zip(weights.chunks_exact(32)).enumerate() {
        let s = ue8m0_to_f32(sc);
        for (j, &w) in w_blk.iter().enumerate() {
            out[g * 32 + j] = fp8_e4m3fn_to_f32(w) * s;
        }
    }
    Ok(out)
}

/// Quantize a row-major `[rows, cols]` BF16 matrix (`u16` bits) into FP8 E4M3FN `[rows, cols]`
/// plus per-row FP32 dequant scales (`absmax / 448.0`, matching `f32_to_fp8_e4m3fn` saturation).
///
/// All-zero or non-finite rows emit `scale = 1.0` and zero FP8 weights; any individual non-finite
/// (`NaN`/`Inf`) entry is sanitized to `0` so it never corrupts the row scale.
pub fn quantize_bf16_rows_to_fp8_e4m3fn(
    bf16_raw: &[u16],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let expected = rows.checked_mul(cols).ok_or_else(|| EngineError::TensorMismatch {
        tensor: "markov_head_fp8".to_owned(),
        reason: format!("dimension overflow for shape [{rows}, {cols}]"),
    })?;
    if bf16_raw.len() != expected {
        return Err(EngineError::TensorMismatch {
            tensor: "markov_head_fp8".to_owned(),
            reason: format!(
                "BF16 slice len {} does not match [{rows}, {cols}] ({expected} elems)",
                bf16_raw.len()
            ),
        });
    }
    if rows == 0 || cols == 0 {
        return Ok((vec![0u8; expected], vec![1.0f32; rows]));
    }

    let mut fp8 = vec![0u8; expected];
    let mut scales = vec![1.0f32; rows];
    fp8.par_chunks_mut(cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .for_each(|(r, (fp8_row, scale_out))| {
            let src_row = &bf16_raw[r * cols..(r + 1) * cols];
            let mut absmax = 0.0f32;
            for &bits in src_row {
                let v = bf16::from_bits(bits).to_f32();
                if v.is_finite() {
                    let av = v.abs();
                    if av > absmax {
                        absmax = av;
                    }
                }
            }
            if absmax <= 1e-30 {
                *scale_out = 1.0f32;
                fp8_row.fill(0u8);
            } else {
                let scale = absmax / FP8_E4M3FN_MAX;
                let inv_scale = FP8_E4M3FN_MAX / absmax;
                *scale_out = scale;
                for (dst, &bits) in fp8_row.iter_mut().zip(src_row.iter()) {
                    let v = bf16::from_bits(bits).to_f32();
                    *dst = if v.is_finite() {
                        f32_to_fp8_e4m3fn(v * inv_scale)
                    } else {
                        0u8
                    };
                }
            }
        });
    Ok((fp8, scales))
}

/// Quantize a row-major `[rows, cols]` BF16 matrix into packed symmetric signed INT4
/// (`-7..=7`, low nibble = even col, high nibble = odd col) plus per-row FP32 scales.
///
/// Requires `cols % 2 == 0`. All-zero / non-finite rows emit `scale = 1.0` and zero weights.
pub fn quantize_bf16_rows_to_int4_sym(
    bf16_raw: &[u16],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    if cols % 2 != 0 {
        return Err(EngineError::TensorMismatch {
            tensor: "markov_head_int4".to_owned(),
            reason: format!("cols ({cols}) must be even for INT4 packing"),
        });
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| EngineError::TensorMismatch {
        tensor: "markov_head_int4".to_owned(),
        reason: format!("dimension overflow for shape [{rows}, {cols}]"),
    })?;
    if bf16_raw.len() != expected {
        return Err(EngineError::TensorMismatch {
            tensor: "markov_head_int4".to_owned(),
            reason: format!(
                "BF16 slice len {} does not match [{rows}, {cols}] ({expected} elems)",
                bf16_raw.len()
            ),
        });
    }
    let half_cols = cols / 2;
    if rows == 0 || cols == 0 {
        return Ok((vec![0u8; rows * half_cols], vec![1.0f32; rows]));
    }

    let mut packed = vec![0u8; rows * half_cols];
    let mut scales = vec![1.0f32; rows];
    packed
        .par_chunks_mut(half_cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .for_each(|(r, (dst_row, scale_out))| {
            let src_row = &bf16_raw[r * cols..(r + 1) * cols];
            let mut absmax = 0.0f32;
            for &bits in src_row {
                let v = bf16::from_bits(bits).to_f32();
                if v.is_finite() {
                    let av = v.abs();
                    if av > absmax {
                        absmax = av;
                    }
                }
            }
            if absmax <= 1e-30 {
                *scale_out = 1.0f32;
                dst_row.fill(0u8);
            } else {
                let scale = absmax / 7.0f32;
                let inv_scale = 7.0f32 / absmax;
                *scale_out = scale;
                for (pair_idx, dst) in dst_row.iter_mut().enumerate() {
                    let v0 = bf16::from_bits(src_row[pair_idx * 2]).to_f32();
                    let v1 = bf16::from_bits(src_row[pair_idx * 2 + 1]).to_f32();
                    let q0 = if v0.is_finite() {
                        (v0 * inv_scale).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    let q1 = if v1.is_finite() {
                        (v1 * inv_scale).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    *dst = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
                }
            }
        });
    Ok((packed, scales))
}
