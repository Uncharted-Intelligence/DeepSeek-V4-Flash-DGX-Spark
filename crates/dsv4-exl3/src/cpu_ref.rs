// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Exact CPU reference implementations for EXL3 `mul1`/`mcg` dequant/linear,
//! routed MoE, DeepSeek-V4 `router_topk`, mHC post-collapse & 20-iter Sinkhorn-Knopp,
//! BF16 row-GEMV, MXFP8 GEMV/BMM, and RMSNorm.
//!
//! Used by GPU numerical parity tests and offline verification.

use half::{bf16, f16};

// EXL3 `mul1` and `mcg` codebook constants & decode math match ExLlamaV3
// (Copyright (c) 2025 Turboderp, MIT; `../../../third_party/LICENSES/exllamav3-MIT.txt`).
pub const CODEBOOK_MUL1: u32 = 0x83DC_D12D;
pub const CODEBOOK_MCG: u32 = 0xCBAC_1FED;

/// Exact 1021-entry `mul1` fp16 table matching `exl3_ref.py:26-31` and `exl3_common.cuh:mul1_2`.
pub fn mul1_table() -> [f16; 1021] {
    let k_inv = f64::from(f16::from_bits(0x1EEE).to_f32());
    let k_bias = f64::from(f16::from_bits(0xC931).to_f32());
    let mut tbl = [f16::ZERO; 1021];
    for (s, entry) in tbl.iter_mut().enumerate() {
        let v = (1024.0 + s as f64) * k_inv + k_bias;
        *entry = f16::from_f64(v);
    }
    tbl
}

fn exl3_decode_with<F>(
    trellis: &[i16],
    in_features: usize,
    out_features: usize,
    k_bits: usize,
    mut decode_state: F,
) -> Vec<f16>
where
    F: FnMut(u32) -> f16,
{
    assert_eq!(in_features % 16, 0);
    assert_eq!(out_features % 16, 0);
    let kt = in_features / 16;
    let nt = out_features / 16;
    let tile_words = 16 * k_bits;
    assert_eq!(trellis.len(), kt * nt * tile_words);

    let words32 = 8 * k_bits;
    let mut w_out = vec![f16::ZERO; in_features * out_features];

    for kr in 0..kt {
        for nc in 0..nt {
            let base = (kr * nt + nc) * tile_words;
            let mut w32 = vec![0u32; words32];
            for j in 0..words32 {
                let lo = trellis[base + 2 * j] as u16 as u32;
                let hi = trellis[base + 2 * j + 1] as u16 as u32;
                w32[j] = (hi << 16) | lo;
            }
            for t in 0..256usize {
                let b0 = t * k_bits + k_bits + 256 * k_bits - 16;
                let b1 = b0 + 16;
                let i0 = (b0 / 32) % words32;
                let i1 = ((b1 - 1) / 32) % words32;
                let s0 = (((b1 - 1) / 32) + 1) * 32 - b1;
                let merged = (u64::from(w32[i0]) << 32) | u64::from(w32[i1]);
                let state = ((merged >> s0) & 0xFFFF) as u32;
                let val = decode_state(state);

                let l = t / 8;
                let i = t % 8;
                let g = l / 8;
                let h = (l % 8) / 4;
                let q = l % 4;
                let r = 2 * q + (i % 2) + 8 * ((i / 2) % 2);
                let c = 2 * g + h + 8 * (i / 4);
                w_out[(kr * 16 + r) * out_features + (nc * 16 + c)] = val;
            }
        }
    }
    w_out
}

/// Decodes an EXL3 `mul1` trellis `[in/16, out/16, 16*K]` (`i16`) into rotated-basis
/// fp16 weight `[in_features, out_features]` (row-major), matching `exl3_ref.py:41-61`.
pub fn exl3_decode_mul1(
    trellis: &[i16],
    in_features: usize,
    out_features: usize,
    k_bits: usize,
) -> Vec<f16> {
    let tbl = mul1_table();
    exl3_decode_with(trellis, in_features, out_features, k_bits, |state| {
        let x = state.wrapping_mul(CODEBOOK_MUL1);
        let bsum = ((x & 0xFF)
            + ((x >> 8) & 0xFF)
            + ((x >> 16) & 0xFF)
            + ((x >> 24) & 0xFF)) as usize;
        tbl[bsum]
    })
}

/// Decodes an EXL3 `mcg` (`0xCBAC1FED`) trellis `[in/16, out/16, 16*K]` (`i16`) into rotated-basis
/// fp16 weight `[in_features, out_features]` (row-major), matching `exl3_common.cuh:mcg_2`.
pub fn exl3_decode_mcg(
    trellis: &[i16],
    in_features: usize,
    out_features: usize,
    k_bits: usize,
) -> Vec<f16> {
    exl3_decode_with(trellis, in_features, out_features, k_bits, |state| {
        let x = (state.wrapping_mul(CODEBOOK_MCG) & 0x8FFF_8FFFu32) ^ 0x3B60_3B60u32;
        let lo = f16::from_bits((x & 0xFFFF) as u16);
        let hi = f16::from_bits(((x >> 16) & 0xFFFF) as u16);
        f16::from_f32(lo.to_f32() + hi.to_f32())
    })
}

/// Converts a standard trellis `[k/16, n/16, 16*K]` into strip layout `[n/128, k/16, 8, 16*K]`
/// matching `mrow.py:to_strips`.
pub fn trellis_to_strips(
    trellis: &[i16],
    in_features: usize,
    out_features: usize,
    k_bits: usize,
) -> Vec<i16> {
    assert_eq!(in_features % 16, 0);
    assert_eq!(out_features % 128, 0);
    let k16 = in_features / 16;
    let n16 = out_features / 16;
    let n_strips = n16 / 8;
    let w = 16 * k_bits;
    assert_eq!(trellis.len(), k16 * n16 * w);

    let mut out = vec![0i16; trellis.len()];
    for s in 0..n_strips {
        for kt in 0..k16 {
            for t in 0..8 {
                let src = (kt * n16 + s * 8 + t) * w;
                let dst = ((s * k16 + kt) * 8 + t) * w;
                out[dst..dst + w].copy_from_slice(&trellis[src..src + w]);
            }
        }
    }
    out
}

/// Normalised 128-wide Sylvester Hadamard transform per 128-element block (in-place).
pub fn had128_blocks_inplace(v: &mut [f32]) {
    assert_eq!(v.len() % 128, 0);
    let scale = 1.0f32 / (128.0f32).sqrt();
    for blk in v.chunks_exact_mut(128) {
        let mut stride = 1;
        while stride < 128 {
            let mut i = 0;
            while i < 128 {
                for j in 0..stride {
                    let a = blk[i + j];
                    let b = blk[i + j + stride];
                    blk[i + j] = a + b;
                    blk[i + j + stride] = a - b;
                }
                i += stride * 2;
            }
            stride <<= 1;
        }
        for x in blk.iter_mut() {
            *x *= scale;
        }
    }
}

/// Exact CPU reference for `y = H(H(x * suh) @ W) * svh` (`exl3_ref.py:77-82`).
pub fn exl3_linear_ref(
    x: &[bf16],
    rows: usize,
    trellis: &[i16],
    suh: &[f16],
    svh: &[f16],
    in_features: usize,
    out_features: usize,
    k_bits: usize,
) -> Vec<f32> {
    let w_f16 = exl3_decode_mul1(trellis, in_features, out_features, k_bits);
    let mut out = vec![0.0f32; rows * out_features];
    for r in 0..rows {
        let mut xh = vec![0.0f32; in_features];
        for k in 0..in_features {
            xh[k] = x[r * in_features + k].to_f32() * suh[k].to_f32();
        }
        had128_blocks_inplace(&mut xh);
        // Round rotated input to fp16 like the Tensor Core A fragment does.
        let xh16: Vec<f32> = xh.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
        let mut y = vec![0.0f32; out_features];
        for k in 0..in_features {
            let xv = xh16[k];
            let w_row = &w_f16[k * out_features..(k + 1) * out_features];
            for n in 0..out_features {
                y[n] += xv * w_row[n].to_f32();
            }
        }
        had128_blocks_inplace(&mut y);
        for n in 0..out_features {
            out[r * out_features + n] = y[n] * svh[n].to_f32();
        }
    }
    out
}

/// Decode one IEEE-like `F8_E4M3FN` byte into `f32`.
pub fn decode_fp8_e4m3fn(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = ((byte >> 3) & 0xF) as i32;
    let mant = (byte & 0x7) as i32;
    let val = if exp == 0 {
        // Subnormal: mant * 2^-9
        (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    };
    if sign != 0 {
        -val
    } else {
        val
    }
}

/// Encode finite `f32` into `F8_E4M3FN` (round-to-nearest-even, saturating at +/-448).
pub fn encode_fp8_e4m3fn_sat(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7Eu8 {
        let v = decode_fp8_e4m3fn(code);
        let err = (ax - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) == 1) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Decode `F8_E8M0` scale byte into `f32` (`e==0` -> `2^-127`, `e==255` -> NaN).
pub fn decode_e8m0(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((u32::from(e)) << 23)
    }
}

/// Exact CPU reference for DeepSeek-V4 `router_topk`.
#[allow(clippy::too_many_arguments)]
pub fn router_topk_ref(
    x: &[bf16],
    w: &[bf16],
    bias: &[f32],
    bias_vl: Option<&[f32]>,
    token_ids: Option<&[i64]>,
    sentinel_lo: i64,
    rows: usize,
    num_experts: usize,
    hidden: usize,
    topk: usize,
    routed_scaling_factor: f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut out_ids = vec![0i32; rows * topk];
    let mut out_w = vec![0.0f32; rows * topk];
    for m in 0..rows {
        let img = match (bias_vl, token_ids) {
            (Some(_), Some(tids)) => {
                let id = tids[m];
                id >= sentinel_lo && id < sentinel_lo + 5
            }
            _ => false,
        };
        let b = if img { bias_vl.unwrap() } else { bias };
        let mut scores = Vec::with_capacity(num_experts);
        let mut wts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut l = 0.0f32;
            for k in 0..hidden {
                l += x[m * hidden + k].to_f32() * w[e * hidden + k].to_f32();
            }
            let sp = if l > 20.0 { l } else { l.exp().ln_1p() };
            let wt = sp.sqrt();
            let sc = wt + b[e];
            scores.push(if sc.is_nan() { -1e30f32 } else { sc });
            wts.push(wt);
        }
        let mut used = vec![false; num_experts];
        let mut chosen = Vec::with_capacity(topk);
        for _ in 0..topk {
            let mut best_i = usize::MAX;
            let mut best_s = f32::NEG_INFINITY;
            for e in 0..num_experts {
                if used[e] {
                    continue;
                }
                let s = scores[e];
                if best_i == usize::MAX || s > best_s || (s == best_s && e < best_i) {
                    best_s = s;
                    best_i = e;
                }
            }
            used[best_i] = true;
            chosen.push(best_i);
        }
        let sum: f32 = chosen.iter().map(|&e| wts[e]).sum();
        let factor = routed_scaling_factor / if sum > 0.0 { sum } else { 1.0 };
        for (s, &e) in chosen.iter().enumerate() {
            out_ids[m * topk + s] = e as i32;
            out_w[m * topk + s] = wts[e] * factor;
        }
    }
    (out_ids, out_w)
}

/// Exact CPU reference for 20-iter Sinkhorn-Knopp mHC mix computation (`test_scap_fit.py:58-69`).
#[allow(clippy::too_many_arguments)]
pub fn mhc_compute_mixes_ref(
    residual: &[bf16],
    hc_fn: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    rows: usize,
    hidden: usize,
    hc: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_post_alpha: f32,
    sinkhorn_iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = hc * hidden;
    let mix_size = hc * (hc + 2);
    let mut pre = vec![0.0f32; rows * hc];
    let mut post = vec![0.0f32; rows * hc];
    let mut comb = vec![0.0f32; rows * hc * hc];
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());

    for t in 0..rows {
        let rrow = &residual[t * d..(t + 1) * d];
        let sq: f64 = rrow
            .iter()
            .map(|&v| {
                let x = f64::from(v.to_f32());
                x * x
            })
            .sum();
        let rms = 1.0 / (sq / (d as f64) + f64::from(rms_eps)).sqrt();
        let mut mixes = vec![0.0f64; mix_size];
        for m in 0..mix_size {
            let mut s = 0.0f64;
            for i in 0..d {
                s += f64::from(rrow[i].to_f32()) * f64::from(hc_fn[m * d + i]);
            }
            mixes[m] = s * rms;
        }
        for j in 0..hc {
            pre[t * hc + j] = (sigmoid(mixes[j] * f64::from(hc_scale[0]) + f64::from(hc_base[j]))
                + f64::from(hc_eps)) as f32;
            post[t * hc + j] = (sigmoid(
                mixes[hc + j] * f64::from(hc_scale[1]) + f64::from(hc_base[hc + j]),
            ) * f64::from(hc_post_alpha)) as f32;
        }
        let mut cm = vec![vec![0.0f64; hc]; hc];
        for j in 0..hc {
            let mut rmax = f64::NEG_INFINITY;
            for k in 0..hc {
                let v = mixes[2 * hc + j * hc + k] * f64::from(hc_scale[2])
                    + f64::from(hc_base[2 * hc + j * hc + k]);
                cm[j][k] = v;
                rmax = rmax.max(v);
            }
            let mut rsum = 0.0;
            for k in 0..hc {
                cm[j][k] = (cm[j][k] - rmax).exp();
                rsum += cm[j][k];
            }
            for k in 0..hc {
                cm[j][k] = cm[j][k] / rsum + f64::from(hc_eps);
            }
        }
        for k in 0..hc {
            let csum: f64 = (0..hc).map(|j| cm[j][k]).sum();
            for j in 0..hc {
                cm[j][k] /= csum + f64::from(hc_eps);
            }
        }
        for _ in 1..sinkhorn_iters {
            for j in 0..hc {
                let rsum: f64 = cm[j].iter().sum();
                for k in 0..hc {
                    cm[j][k] /= rsum + f64::from(hc_eps);
                }
            }
            for k in 0..hc {
                let csum: f64 = (0..hc).map(|j| cm[j][k]).sum();
                for j in 0..hc {
                    cm[j][k] /= csum + f64::from(hc_eps);
                }
            }
        }
        for j in 0..hc {
            for k in 0..hc {
                comb[(t * hc + j) * hc + k] = cm[j][k] as f32;
            }
        }
    }
    (pre, post, comb)
}

/// Exact CPU reference for MXFP8 batched GEMV/BMM (`F8_E4M3` + `F8_E8M0`).
/// When `scale_row_block == 32` (checkpoint default `weight_block_size: [32, 32]`),
/// `w_scale` has shape `[groups * n / 32, k / 32]`. When `scale_row_block == 1`, `[groups * n, k / 32]`.
#[allow(clippy::too_many_arguments)]
pub fn mxfp8_bmm_ref(
    x: &[bf16],
    w_fp8: &[u8],
    w_scale: &[u8],
    rows: usize,
    groups: usize,
    k: usize,
    n: usize,
    scale_row_block: usize,
) -> Vec<f32> {
    assert_eq!(k % 32, 0);
    assert!(scale_row_block == 32 || scale_row_block == 1);
    if scale_row_block == 32 {
        assert_eq!(n % 32, 0);
    }
    let k_blocks = k / 32;
    let mut out = vec![0.0f32; rows * groups * n];
    for r in 0..rows {
        for g in 0..groups {
            for c in 0..n {
                let w_row = g * n + c;
                let s_row = w_row / scale_row_block;
                let mut acc = 0.0f32;
                for j in 0..k {
                    let xv = x[(r * groups + g) * k + j].to_f32();
                    let wf = decode_fp8_e4m3fn(w_fp8[w_row * k + j]);
                    let sc = decode_e8m0(w_scale[s_row * k_blocks + j / 32]);
                    acc += xv * (wf * sc);
                }
                out[(r * groups + g) * n + c] = acc;
            }
        }
    }
    out
}

/// Exact CPU reference for `mhc_post_collapse_norm` (`mhc.py:55-74`).
#[allow(clippy::too_many_arguments)]
pub fn mhc_post_collapse_norm_ref(
    x: &[bf16],
    residual: &[bf16],
    comb: &[f32],
    post: &[f32],
    pre: &[f32],
    norm_w: &[bf16],
    rows: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<bf16>, Vec<bf16>) {
    let hc = 4;
    let mut residual_out = vec![bf16::ZERO; rows * hc * hidden];
    let mut layer_input = vec![bf16::ZERO; rows * hidden];
    for t in 0..rows {
        let mut rounded = vec![0.0f32; hidden];
        let mut sq = 0.0f64;
        for c in 0..hidden {
            let xv = f64::from(x[t * hidden + c].to_f32());
            let mut col = 0.0f64;
            for o in 0..hc {
                let mut v = f64::from(post[t * hc + o]) * xv;
                for i in 0..hc {
                    v += f64::from(comb[(t * hc + i) * hc + o])
                        * f64::from(residual[(t * hc + i) * hidden + c].to_f32());
                }
                let ob = bf16::from_f32(v as f32);
                residual_out[(t * hc + o) * hidden + c] = ob;
                col += f64::from(pre[t * hc + o]) * f64::from(ob.to_f32());
            }
            let rb = bf16::from_f32(col as f32).to_f32();
            rounded[c] = rb;
            sq += f64::from(rb) * f64::from(rb);
        }
        let scale = 1.0f32 / ((sq as f32) / (hidden as f32) + eps).sqrt();
        for c in 0..hidden {
            layer_input[t * hidden + c] = bf16::from_f32(rounded[c] * scale * norm_w[c].to_f32());
        }
    }
    (residual_out, layer_input)
}
