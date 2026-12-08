// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::config::LiveEngineOptions;
use super::gpu_memory::OwnedGpuMemory;
use crate::drafter::{ConfGateConfig, ConfGateMode};
use crate::weights::{
    BackboneLayerWeights, CompressorWeights, DrafterLayerWeights, DrafterWeights, HcHeadWeights,
    IndexerWeights, LinearWeight, MhcWeights, SharedExpertDenseWeights,
};
use dsv4_core::{
    Codebook, DType, DevicePtr, EngineConfig, EngineError, Exl3MoePlan, ModelConfig, Result,
};
use dsv4_loader::{
    CheckpointIndex, FileWeightLoader, Fp8Block128Weight, HostTensor, Mxfp8ShardMode,
    WfmtE2m3Weight, WfmtOverlay,
};
use std::path::Path;

pub(super) struct WeightLoadPolicy {
    pub use_v4_online_e2m3: bool,
    pub v4_drafter_head_fmt: i32,
    pub v4_drafter_body_fmt: i32,
    pub v4_e2m2_start_layer: usize,
    pub v4_e2m1_start_layer: usize,
    pub use_v4_fp8_mhc: bool,
    pub use_v4_bf16_mhc: bool,
    pub use_v4_fp8_comp: bool,
    pub tp_size: usize,
    pub tp_rank: usize,
    pub idx_col_parallel_active: bool,
    pub state_ring_cap: usize,
    pub swa_layer_bytes: usize,
}

impl WeightLoadPolicy {
    pub fn from_env(
        tp_size: usize,
        tp_rank: usize,
        idx_col_parallel_active: bool,
        swa_layer_bytes: usize,
    ) -> Self {
        let use_v4_online_e2m3 =
            std::env::var("DSV4_ONLINE_E2M3").map(|v| v != "0").unwrap_or(true);
        let parse_wfmt_env = |var: &str, default_fmt: i32| -> i32 {
            if let Ok(v) = std::env::var(var) {
                if let Ok(f) = v.trim().parse::<i32>() {
                    if (1..=3).contains(&f) {
                        return f;
                    }
                }
            }
            default_fmt
        };
        let v4_drafter_head_fmt = if use_v4_online_e2m3 {
            parse_wfmt_env("DSV4_DRAFTER_HEAD_FMT", 2)
        } else {
            0
        };
        let v4_drafter_body_fmt = if use_v4_online_e2m3 {
            parse_wfmt_env("DSV4_DRAFTER_BODY_FMT", 3)
        } else {
            0
        };
        let v4_e2m2_start_layer: usize = std::env::var("DSV4_E2M2_START_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(43);
        let v4_e2m1_start_layer: usize = std::env::var("DSV4_E2M1_START_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(43);
        let use_v4_fp8_mhc = std::env::var("DSV4_FP8_MHC").map(|v| v != "0").unwrap_or(true);
        let use_v4_bf16_mhc = std::env::var("DSV4_BF16_MHC").map(|v| v != "0").unwrap_or(true);
        let use_v4_fp8_comp = std::env::var("DSV4_FP8_COMP").map(|v| v != "0").unwrap_or(true);

        Self {
            use_v4_online_e2m3,
            v4_drafter_head_fmt,
            v4_drafter_body_fmt,
            v4_e2m2_start_layer,
            v4_e2m1_start_layer,
            use_v4_fp8_mhc,
            use_v4_bf16_mhc,
            use_v4_fp8_comp,
            tp_size,
            tp_rank,
            idx_col_parallel_active,
            state_ring_cap: 512,
            swa_layer_bytes,
        }
    }

    pub fn layer_dense_fmt(&self, lid: usize) -> i32 {
        if !self.use_v4_online_e2m3 {
            1
        } else if lid >= self.v4_e2m1_start_layer {
            2
        } else if lid >= self.v4_e2m2_start_layer {
            3
        } else {
            1
        }
    }
}

pub(super) fn parse_wfmt_env(var: &str, default_fmt: i32) -> i32 {
    if let Ok(v) = std::env::var(var) {
        if let Ok(f) = v.trim().parse::<i32>() {
            if (1..=3).contains(&f) {
                return f;
            }
        }
    }
    default_fmt
}

pub(super) fn quantize_fp8_to_wfmt(fp8: &Fp8Block128Weight, fmt: i32) -> Result<WfmtE2m3Weight> {
    match fmt {
        2 => dsv4_loader::quantize_fp8_to_e2m1rel32(fp8),
        3 => dsv4_loader::quantize_fp8_to_e2m2rel32(fp8),
        _ => dsv4_loader::quantize_fp8_to_e2m3rel32(fp8),
    }
}

fn f32_bytes_to_bf16(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
        let bf16 = ((bits.wrapping_add(rounding)) >> 16) as u16;
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

fn f32_rows_to_fp8_e4m3(bytes: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut fp8 = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row_bytes = &bytes[r * cols * 4..(r + 1) * cols * 4];
        let mut amax = 0.0f32;
        for c in row_bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = (amax / 448.0).max(1e-12);
        scales.push(sc);
        let inv = 1.0f32 / sc;
        for c in row_bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            fp8.push(dsv4_loader::woa_qdq::f32_to_fp8_e4m3fn(v * inv));
        }
    }
    (fp8, scales)
}

fn upload_mhc_fn(
    owned: &mut OwnedGpuMemory,
    fn_data: &[u8],
    hidden_size: usize,
    policy: &WeightLoadPolicy,
) -> Result<(DevicePtr, bool, DevicePtr)> {
    if policy.use_v4_fp8_mhc {
        let cols = 4 * hidden_size;
        let (fp8, scales) = f32_rows_to_fp8_e4m3(fn_data, 24, cols);
        Ok((owned.upload_bytes(&fp8)?, false, owned.upload_slice(&scales)?))
    } else if policy.use_v4_bf16_mhc {
        Ok((
            owned.upload_bytes(&f32_bytes_to_bf16(fn_data))?,
            true,
            DevicePtr::NULL,
        ))
    } else {
        Ok((owned.upload_bytes(fn_data)?, false, DevicePtr::NULL))
    }
}

fn is_wfmt_key(wfmt_overlay: Option<&WfmtOverlay>, prefix: &str) -> bool {
    wfmt_overlay
        .and_then(|ov| ov.weight_formats.get(&format!("{prefix}.weight")))
        .map(String::as_str)
        == Some("e2m3rel32")
}

fn load_v4_lin(
    owned: &mut OwnedGpuMemory,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    wfmt_overlay: Option<&WfmtOverlay>,
    prefix: &str,
    shard_mode: Mxfp8ShardMode,
    v4_dense_fmt: i32,
) -> Result<LinearWeight> {
    let w_key = format!("{prefix}.weight");
    if let Some(ov) = wfmt_overlay {
        if ov.weight_formats.get(&w_key).map(String::as_str) == Some("e2m3rel32") {
            if v4_dense_fmt == 2 || v4_dense_fmt == 3 {
                let w = loader.load_fp8_block128(index, prefix, shard_mode)?;
                let qw = quantize_fp8_to_wfmt(&w, v4_dense_fmt)?;
                return Ok(LinearWeight::WfmtE2m3(
                    owned.upload_wfmt_with_fmt(&qw, v4_dense_fmt)?,
                ));
            }
            let w = loader.load_wfmt_e2m3(index, ov, prefix, shard_mode)?;
            return Ok(LinearWeight::WfmtE2m3(owned.upload_wfmt_e2m3(&w)?));
        }
    }
    let w = loader.load_fp8_block128(index, prefix, shard_mode)?;
    Ok(LinearWeight::Fp8Block128(owned.upload_fp8_block128(&w)?))
}

pub(super) fn load_lm_head(
    owned: &mut OwnedGpuMemory,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    policy: &WeightLoadPolicy,
    n_spec: usize,
) -> Result<(LinearWeight, Option<Fp8Block128Weight>)> {
    let mut v4_fp8_head_host: Option<Fp8Block128Weight> = None;
    let head_slice = loader.load_tensor_tp_slice(index, "head.weight", Some(0))?;
    let out_features = head_slice.shape[0];
    let in_features = head_slice.shape[1];
    let use_fp8_head = std::env::var("DSV4_TARGET_FP8_HEAD")
        .ok()
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(true);
    let lm_head = if use_fp8_head && out_features % 128 == 0 && in_features % 128 == 0 {
        let fp8_head = dsv4_loader::quantize_bf16_to_fp8_block128(
            &head_slice.data,
            out_features,
            in_features,
        )?;
        let lm_head_fmt = parse_wfmt_env("DSV4_LM_HEAD_FMT", 1);
        let lin = if policy.use_v4_online_e2m3 && out_features % 8 == 0 && in_features % 256 == 0 {
            let fmt_label = match lm_head_fmt {
                2 => "e2m1rel32",
                3 => "e2m2rel32",
                _ => "e2m3rel32",
            };
            let w_head = quantize_fp8_to_wfmt(&fp8_head, lm_head_fmt)?;
            let view = owned.upload_wfmt_with_fmt(&w_head, lm_head_fmt)?;
            tracing::info!(
                tp_rank = policy.tp_rank,
                out_features,
                in_features,
                fmt = lm_head_fmt,
                fmt_label,
                "boot-quantized V4 Flash lm_head to online wfmt"
            );
            LinearWeight::WfmtE2m3(view)
        } else {
            let view = owned.upload_fp8_block128(&fp8_head)?;
            tracing::info!(
                tp_rank = policy.tp_rank,
                out_features,
                in_features,
                has_wgemm = !view.wgemm_fp8.is_null(),
                "boot-quantized V4 Flash lm_head to FP8 block-128"
            );
            LinearWeight::Fp8Block128(view)
        };
        if policy.v4_drafter_head_fmt > 1
            && n_spec > 0
            && out_features % 8 == 0
            && in_features % 256 == 0
        {
            v4_fp8_head_host = Some(fp8_head);
        }
        lin
    } else {
        let ptr = owned.upload_bytes(&head_slice.data)?;
        LinearWeight::Bf16 {
            ptr,
            in_features,
            out_features,
        }
    };
    Ok((lm_head, v4_fp8_head_host))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_backbone_layer(
    owned: &mut OwnedGpuMemory,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    plan: &Exl3MoePlan,
    wfmt_overlay: Option<&WfmtOverlay>,
    model_cfg: &ModelConfig,
    cfg_in: &EngineConfig,
    policy: &WeightLoadPolicy,
    swa_caches: &mut Vec<DevicePtr>,
    lid: usize,
) -> Result<BackboneLayerWeights> {
    let cr = model_cfg.compress_ratio(lid);
    let hidden = model_cfg.hidden_size;

    let load_mhc = |owned: &mut OwnedGpuMemory, kind: &str| -> Result<MhcWeights> {
        let fn_name = format!("layers.{lid}.hc_{kind}_fn");
        let fn_tensor = loader.load_tensor(index, &fn_name)?;
        let (fn_w, fn_is_bf16, fn_scale) =
            upload_mhc_fn(owned, &fn_tensor.data, model_cfg.hidden_size, policy)?;
        let base = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.hc_{kind}_base"))?
                .data,
        )?;
        let scale = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.hc_{kind}_scale"))?
                .data,
        )?;
        let norm_w = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.{kind}_norm.weight"))?
                .data,
        )?;
        Ok(MhcWeights {
            fn_w,
            base,
            scale,
            norm_w,
            fn_tp_sharded: false,
            fn_is_bf16,
            fn_scale,
        })
    };

    let attn_mhc = load_mhc(owned, "attn")?;
    let ffn_mhc = load_mhc(owned, "ffn")?;
    let attn_sink = owned.upload_bytes(
        &loader
            .load_tensor_tp_slice(index, &format!("layers.{lid}.attn.attn_sink"), Some(0))?
            .data,
    )?;
    let q_norm_w = owned.upload_bytes(
        &loader
            .load_tensor(index, &format!("layers.{lid}.attn.q_norm.weight"))?
            .data,
    )?;
    let kv_norm_w = owned.upload_bytes(
        &loader
            .load_tensor(index, &format!("layers.{lid}.attn.kv_norm.weight"))?
            .data,
    )?;

    let v4_dense_fmt = policy.layer_dense_fmt(lid);
    let mut pending_wqa_wkv_host: Option<(WfmtE2m3Weight, WfmtE2m3Weight, i32)> = None;
    let (wq_a, wkv, mut wq_a_wkv, wq_b, wo_a_fp8_batched, wo_a_wfmt_batched, wo_b) = {
        let wqa_p = format!("layers.{lid}.attn.wq_a");
        let wkv_p = format!("layers.{lid}.attn.wkv");
        let (wq_a, wkv, wq_a_wkv) =
            if is_wfmt_key(wfmt_overlay, &wqa_p) && is_wfmt_key(wfmt_overlay, &wkv_p) {
                if v4_dense_fmt == 2 || v4_dense_fmt == 3 {
                    let wqa_fp8 =
                        loader.load_fp8_block128(index, &wqa_p, Mxfp8ShardMode::Replicated)?;
                    let wkv_fp8 =
                        loader.load_fp8_block128(index, &wkv_p, Mxfp8ShardMode::Replicated)?;
                    let wqa_w = quantize_fp8_to_wfmt(&wqa_fp8, v4_dense_fmt)?;
                    let wkv_w = quantize_fp8_to_wfmt(&wkv_fp8, v4_dense_fmt)?;
                    pending_wqa_wkv_host = Some((wqa_w, wkv_w, v4_dense_fmt));
                } else {
                    let ov = wfmt_overlay.expect("is_wfmt_key implies overlay");
                    let wqa_w =
                        loader.load_wfmt_e2m3(index, ov, &wqa_p, Mxfp8ShardMode::Replicated)?;
                    let wkv_w =
                        loader.load_wfmt_e2m3(index, ov, &wkv_p, Mxfp8ShardMode::Replicated)?;
                    pending_wqa_wkv_host = Some((wqa_w, wkv_w, 1));
                }
                let dummy = LinearWeight::Bf16 {
                    ptr: DevicePtr::NULL,
                    in_features: 0,
                    out_features: 0,
                };
                (dummy.clone(), dummy, None)
            } else if !is_wfmt_key(wfmt_overlay, &wqa_p) && !is_wfmt_key(wfmt_overlay, &wkv_p) {
                let wqa_w = loader.load_fp8_block128(index, &wqa_p, Mxfp8ShardMode::Replicated)?;
                let wkv_w = loader.load_fp8_block128(index, &wkv_p, Mxfp8ShardMode::Replicated)?;
                let fused = owned.fuse_shared_w13_fp8(&wqa_w, &wkv_w)?;
                let dummy = LinearWeight::Bf16 {
                    ptr: DevicePtr::NULL,
                    in_features: 0,
                    out_features: 0,
                };
                (dummy.clone(), dummy, Some(fused))
            } else {
                let wqa_l = load_v4_lin(
                    owned,
                    loader,
                    index,
                    wfmt_overlay,
                    &wqa_p,
                    Mxfp8ShardMode::Replicated,
                    v4_dense_fmt,
                )?;
                let wkv_l = load_v4_lin(
                    owned,
                    loader,
                    index,
                    wfmt_overlay,
                    &wkv_p,
                    Mxfp8ShardMode::Replicated,
                    v4_dense_fmt,
                )?;
                (wqa_l, wkv_l, None)
            };
        let wq_b = load_v4_lin(
            owned,
            loader,
            index,
            wfmt_overlay,
            &format!("layers.{lid}.attn.wq_b"),
            Mxfp8ShardMode::ColumnParallel,
            v4_dense_fmt,
        )?;
        let wo_a_host = loader.load_fp8_block128(
            index,
            &format!("layers.{lid}.attn.wo_a"),
            Mxfp8ShardMode::ColumnParallel,
        )?;
        let local_o_groups = model_cfg.local_o_groups(policy.tp_size)?;
        let heads_per_group = model_cfg.num_attention_heads / model_cfg.o_groups;
        let (wo_a_fp8_batched, wo_a_wfmt_batched) = if policy.use_v4_online_e2m3 {
            let wo_a_e2m = quantize_fp8_to_wfmt(&wo_a_host, v4_dense_fmt)?;
            (
                None,
                Some(owned.upload_wfmt_e2m3_batched_with_fmt(
                    &wo_a_e2m,
                    local_o_groups,
                    model_cfg.o_lora_rank,
                    heads_per_group * model_cfg.head_dim,
                    v4_dense_fmt,
                )?),
            )
        } else {
            (
                Some(owned.upload_fp8_block128_batched(
                    &wo_a_host,
                    local_o_groups,
                    model_cfg.o_lora_rank,
                    heads_per_group * model_cfg.head_dim,
                )?),
                None,
            )
        };
        let wo_b = load_v4_lin(
            owned,
            loader,
            index,
            wfmt_overlay,
            &format!("layers.{lid}.attn.wo_b"),
            Mxfp8ShardMode::RowParallel,
            v4_dense_fmt,
        )?;
        (wq_a, wkv, wq_a_wkv, wq_b, wo_a_fp8_batched, wo_a_wfmt_batched, wo_b)
    };

    let swa_kv_cache = owned.alloc_zeroed(policy.swa_layer_bytes)?;
    swa_caches.push(swa_kv_cache);

    // Compressor weights (compressed KV pool pointer bound after fixed-memory `mem_info()` sizing).
    // Horizontally fuse `[wkv (512); optional wgate (512); optional idx.weights_proj (32)]` into
    // ONE contiguous BF16 matrix (`0` extra VRAM — individual pointers are 256B-aligned sub-slices)
    // so normal decoding collapses 3->1 (`cr > 1`) / 2->1 (`cr == 1`) `bf16_row_gemv` launches.
    let is_kv_src = model_cfg.is_kv_source(lid);
    let is_idx_src = model_cfg.is_index_source(lid);
    let coff = if cr == 4 { 2 } else { 1 };
    let repl_v4_cr128_comp = policy.tp_size == 2
        && cr == 128
        && !is_idx_src
        && policy.use_v4_online_e2m3
        && std::env::var("DSV4_CR128_REPL_COMP")
            .map(|v| v == "1")
            .unwrap_or(false);
    let use_v4_tp2_comp_split = policy.tp_size == 2 && cr > 1;
    let mut fused_weights_proj_bf16: Option<DevicePtr> = None;
    let compressor = if is_kv_src && use_v4_tp2_comp_split {
        let norm_w = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.norm.weight"))?
                .data,
        )?;
        let (mut fused_host, mut fused_out_dim, tp2_kv_gate_split) = if repl_v4_cr128_comp {
            let mut wkv_bytes = loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.wkv.weight"))?
                .data;
            let wgate_bytes = loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.wgate.weight"))?
                .data;
            wkv_bytes.extend_from_slice(&wgate_bytes);
            (wkv_bytes, 2 * coff * model_cfg.head_dim, false)
        } else {
            let kv_tensor_name = if policy.tp_rank == 0 {
                format!("layers.{lid}.attn.compressor.wkv.weight")
            } else {
                format!("layers.{lid}.attn.compressor.wgate.weight")
            };
            (
                loader.load_tensor(index, &kv_tensor_name)?.data,
                coff * model_cfg.head_dim,
                true,
            )
        };
        if is_idx_src {
            let icomp_name = if policy.tp_rank == 0 {
                format!("layers.{lid}.attn.indexer.compressor.wkv.weight")
            } else {
                format!("layers.{lid}.attn.indexer.compressor.wgate.weight")
            };
            let icomp_part = loader.load_tensor(index, &icomp_name)?.data;
            fused_host.extend_from_slice(&icomp_part);
            fused_out_dim += 2 * model_cfg.index_head_dim;
            fused_weights_proj_bf16 = Some(
                owned.upload_bytes(
                    &loader
                        .load_tensor(
                            index,
                            &format!("layers.{lid}.attn.indexer.weights_proj.weight"),
                        )?
                        .data,
                )?,
            );
        }
        let fuse_v4_qkv_comp = policy.tp_size == 2
            && std::env::var("DSV4_FUSE_QKV_COMP")
                .map(|v| v != "0")
                .unwrap_or(true);
        let mut fused_into_wq_a_wkv = false;
        let (fused_proj_bf16, fused_proj_linear) =
            if policy.use_v4_fp8_comp && fused_out_dim % 128 == 0 && hidden % 128 == 0 {
                let fp8_w =
                    dsv4_loader::quantize_bf16_to_fp8_block128(&fused_host, fused_out_dim, hidden)?;
                let lin = if policy.use_v4_online_e2m3 && fused_out_dim % 8 == 0 && hidden % 256 == 0
                {
                    let comp_w = quantize_fp8_to_wfmt(&fp8_w, v4_dense_fmt)?;
                    let comp_fmt = v4_dense_fmt;
                    if fuse_v4_qkv_comp {
                        if let Some((wqa_w, wkv_w, fmt)) = pending_wqa_wkv_host.take() {
                            if fmt == comp_fmt {
                                wq_a_wkv = Some(owned.fuse_three_wfmt_with_fmt(
                                    &wqa_w, &wkv_w, &comp_w, fmt,
                                )?);
                                fused_into_wq_a_wkv = true;
                                None
                            } else {
                                wq_a_wkv =
                                    Some(owned.fuse_shared_w13_wfmt_with_fmt(&wqa_w, &wkv_w, fmt)?);
                                Some(LinearWeight::WfmtE2m3(
                                    owned.upload_wfmt_with_fmt(&comp_w, comp_fmt)?,
                                ))
                            }
                        } else {
                            Some(LinearWeight::WfmtE2m3(
                                owned.upload_wfmt_with_fmt(&comp_w, comp_fmt)?,
                            ))
                        }
                    } else {
                        Some(LinearWeight::WfmtE2m3(
                            owned.upload_wfmt_with_fmt(&comp_w, comp_fmt)?,
                        ))
                    }
                } else {
                    Some(LinearWeight::Fp8Block128(owned.upload_fp8_block128(&fp8_w)?))
                };
                (DevicePtr::NULL, lin)
            } else {
                (owned.upload_bytes(&fused_host)?, None)
            };
        let ape_bf16 = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.ape"))?
                .data,
        )?;
        let ring_bytes = cfg_in.max_num_seqs
            * policy.state_ring_cap
            * (2 * coff * model_cfg.head_dim)
            * DType::F32.byte_size();
        let state_ring = owned.alloc_zeroed(ring_bytes)?;
        Some(CompressorWeights {
            wkv_bf16: DevicePtr::NULL,
            wgate_bf16: None,
            fused_proj_bf16,
            fused_proj_out_dim: fused_out_dim,
            fused_includes_idx_weights: false,
            norm_w,
            compressed_kv_cache: DevicePtr::NULL,
            state_ring,
            state_ring_capacity: policy.state_ring_cap,
            ape_bf16,
            compress_offset: coff,
            tp2_kv_gate_split,
            fused_proj_linear,
            fused_into_wq_a_wkv,
        })
    } else if is_kv_src {
        let wkv_bytes = loader
            .load_tensor(index, &format!("layers.{lid}.attn.compressor.wkv.weight"))?
            .data;
        let norm_w = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.norm.weight"))?
                .data,
        )?;
        let wgate_bytes = if cr > 1 {
            Some(
                loader
                    .load_tensor(index, &format!("layers.{lid}.attn.compressor.wgate.weight"))?
                    .data,
            )
        } else {
            None
        };
        let wproj_bytes = if is_idx_src {
            Some(
                loader
                    .load_tensor(
                        index,
                        &format!("layers.{lid}.attn.indexer.weights_proj.weight"),
                    )?
                    .data,
            )
        } else {
            None
        };
        let row_bytes = hidden * 2;
        let expected_wkv = model_cfg.head_dim * row_bytes;
        let expected_wproj = model_cfg.index_n_heads * row_bytes;
        let can_fuse = wkv_bytes.len() == expected_wkv
            && wgate_bytes
                .as_ref()
                .map_or(true, |b| b.len() == expected_wkv)
            && wproj_bytes
                .as_ref()
                .map_or(true, |b| b.len() == expected_wproj);
        let (
            wkv_bf16,
            wgate_bf16,
            fused_proj_bf16,
            fused_proj_out_dim,
            fused_includes_idx_weights,
        ) = if can_fuse {
            let total_bytes = wkv_bytes.len()
                + wgate_bytes.as_ref().map_or(0, Vec::len)
                + wproj_bytes.as_ref().map_or(0, Vec::len);
            let mut fused_host = Vec::with_capacity(total_bytes);
            fused_host.extend_from_slice(&wkv_bytes);
            let wgate_off = fused_host.len();
            if let Some(ref wg) = wgate_bytes {
                fused_host.extend_from_slice(wg);
            }
            let wproj_off = fused_host.len();
            if let Some(ref wp) = wproj_bytes {
                fused_host.extend_from_slice(wp);
            }
            let base = owned.upload_bytes(&fused_host)?;
            let wg_ptr = wgate_bytes.as_ref().map(|_| base.offset_bytes(wgate_off));
            if wproj_bytes.is_some() {
                fused_weights_proj_bf16 = Some(base.offset_bytes(wproj_off));
            }
            let out_dim = model_cfg.head_dim
                + if wgate_bytes.is_some() {
                    model_cfg.head_dim
                } else {
                    0
                }
                + if wproj_bytes.is_some() {
                    model_cfg.index_n_heads
                } else {
                    0
                };
            (base, wg_ptr, base, out_dim, wproj_bytes.is_some())
        } else {
            let wkv_ptr = owned.upload_bytes(&wkv_bytes)?;
            let wg_ptr = match wgate_bytes {
                Some(ref wg) => Some(owned.upload_bytes(wg)?),
                None => None,
            };
            if let Some(ref wp) = wproj_bytes {
                fused_weights_proj_bf16 = Some(owned.upload_bytes(wp)?);
            }
            (wkv_ptr, wg_ptr, DevicePtr::NULL, 0, false)
        };
        let coff = if cr == 4 { 2 } else { 1 };
        let ape_bf16 = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.attn.compressor.ape"))?
                .data,
        )?;
        let state_ring = if cr > 1 {
            let ring_bytes = cfg_in.max_num_seqs
                * policy.state_ring_cap
                * (2 * coff * model_cfg.head_dim)
                * DType::F32.byte_size();
            owned.alloc_zeroed(ring_bytes)?
        } else {
            // Non-null tiny sentinel for `cr == 1` so compressor dispatch uses exact `page_tokens`.
            owned.alloc_zeroed(256)?
        };
        Some(CompressorWeights {
            wkv_bf16,
            wgate_bf16,
            fused_proj_bf16,
            fused_proj_out_dim,
            fused_includes_idx_weights,
            norm_w,
            compressed_kv_cache: DevicePtr::NULL,
            state_ring,
            state_ring_capacity: policy.state_ring_cap,
            ape_bf16,
            compress_offset: coff,
            tp2_kv_gate_split: false,
            fused_proj_linear: None,
            fused_into_wq_a_wkv: false,
        })
    } else {
        None
    };
    if let Some((wqa_w, wkv_w, fmt)) = pending_wqa_wkv_host.take() {
        wq_a_wkv = Some(owned.fuse_shared_w13_wfmt_with_fmt(&wqa_w, &wkv_w, fmt)?);
    }

    // Indexer weights (`k_cache_fp8` pointer bound after `mem_info()` KV pool sizing).
    let indexer = if is_idx_src {
        let weights_proj_bf16 = match fused_weights_proj_bf16 {
            Some(ptr) => ptr,
            None => owned.upload_bytes(
                &loader
                    .load_tensor(
                        index,
                        &format!("layers.{lid}.attn.indexer.weights_proj.weight"),
                    )?
                    .data,
            )?,
        };
        let (wq_b_shard_mode, wq_b_local_heads) = if policy.idx_col_parallel_active {
            (
                Mxfp8ShardMode::ColumnParallel,
                model_cfg.index_n_heads / policy.tp_size,
            )
        } else {
            (Mxfp8ShardMode::Replicated, model_cfg.index_n_heads)
        };
        let wq_b_linear = load_v4_lin(
            owned,
            loader,
            index,
            wfmt_overlay,
            &format!("layers.{lid}.attn.indexer.wq_b"),
            wq_b_shard_mode,
            v4_dense_fmt,
        )?;
        let (icomp_wkv, icomp_wgate) = if use_v4_tp2_comp_split {
            (DevicePtr::NULL, None)
        } else {
            let wkv = owned.upload_bytes(
                &loader
                    .load_tensor(
                        index,
                        &format!("layers.{lid}.attn.indexer.compressor.wkv.weight"),
                    )?
                    .data,
            )?;
            let wgate = owned.upload_bytes(
                &loader
                    .load_tensor(
                        index,
                        &format!("layers.{lid}.attn.indexer.compressor.wgate.weight"),
                    )?
                    .data,
            )?;
            (wkv, Some(wgate))
        };
        let icomp_ape = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.attn.indexer.compressor.ape"))?
                .data,
        )?;
        let icomp_norm = owned.upload_bytes(
            &loader
                .load_tensor(
                    index,
                    &format!("layers.{lid}.attn.indexer.compressor.norm.weight"),
                )?
                .data,
        )?;
        let icomp_ring = owned.alloc_zeroed(
            cfg_in.max_num_seqs
                * policy.state_ring_cap
                * (2 * 2 * model_cfg.index_head_dim)
                * DType::F32.byte_size(),
        )?;
        let icomp = CompressorWeights {
            wkv_bf16: icomp_wkv,
            wgate_bf16: icomp_wgate,
            fused_proj_bf16: DevicePtr::NULL,
            fused_proj_out_dim: 0,
            fused_includes_idx_weights: false,
            norm_w: icomp_norm,
            compressed_kv_cache: DevicePtr::NULL,
            state_ring: icomp_ring,
            state_ring_capacity: policy.state_ring_cap,
            ape_bf16: icomp_ape,
            compress_offset: 2,
            tp2_kv_gate_split: false,
            fused_proj_linear: None,
            fused_into_wq_a_wkv: false,
        };
        Some(IndexerWeights {
            weights_proj_bf16,
            wq_b_linear,
            idx_compressor: Some(icomp),
            wq_b_local_heads,
            k_cache_fp8: DevicePtr::NULL,
        })
    } else {
        None
    };

    // Router weights + bias + VL bias (or `tid2eid` on V4 Flash hash MoE layers).
    let router_w_bf16 = owned.upload_bytes(
        &loader
            .load_tensor(index, &format!("layers.{lid}.ffn.gate.weight"))?
            .data,
    )?;
    let (router_bias_f32, router_bias_vl_f32, tid2eid_i32) = if model_cfg.is_hash_moe_layer(lid) {
        let tid_host = loader.load_tensor(index, &format!("layers.{lid}.ffn.gate.tid2eid"))?;
        let tid_i64: &[i64] = bytemuck::cast_slice(&tid_host.data);
        let tid_i32: Vec<i32> = tid_i64.iter().map(|&x| x as i32).collect();
        let ptr = owned.upload_slice(&tid_i32)?;
        (DevicePtr::NULL, DevicePtr::NULL, ptr)
    } else {
        let bias = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.ffn.gate.bias"))?
                .data,
        )?;
        let vl_name = format!("layers.{lid}.ffn.gate.bias_vl");
        let bias_vl = if index.is_tensor_available(&vl_name) {
            owned.upload_bytes(&loader.load_tensor(index, &vl_name)?.data)?
        } else {
            bias
        };
        (bias, bias_vl, DevicePtr::NULL)
    };

    // Routed MoE + shared expert bank.
    let (moe_bank, moe_codebook, shared_experts) = {
        let experts_prefix = format!("model.layers.{lid}.mlp.experts");
        let bank_host =
            loader.load_routed_moe_bank(index, plan, lid, &experts_prefix, None)?;
        let view = owned.upload_moe_bank(&bank_host)?;
        drop(bank_host);

        let se = if model_cfg.n_shared_experts > 0 {
            let se_prefix = format!("layers.{lid}.ffn.shared_experts");
            let w13 = if is_wfmt_key(wfmt_overlay, &format!("{se_prefix}.w1")) {
                let ov = wfmt_overlay.expect("is_wfmt_key implies overlay");
                if v4_dense_fmt == 2 || v4_dense_fmt == 3 {
                    let w1_fp8 = loader.load_fp8_block128(
                        index,
                        &format!("{se_prefix}.w1"),
                        Mxfp8ShardMode::ColumnParallel,
                    )?;
                    let w3_fp8 = loader.load_fp8_block128(
                        index,
                        &format!("{se_prefix}.w3"),
                        Mxfp8ShardMode::ColumnParallel,
                    )?;
                    let w1 = quantize_fp8_to_wfmt(&w1_fp8, v4_dense_fmt)?;
                    let w3 = quantize_fp8_to_wfmt(&w3_fp8, v4_dense_fmt)?;
                    owned.fuse_shared_w13_wfmt_with_fmt(&w1, &w3, v4_dense_fmt)?
                } else {
                    let w1 = loader.load_wfmt_e2m3(
                        index,
                        ov,
                        &format!("{se_prefix}.w1"),
                        Mxfp8ShardMode::ColumnParallel,
                    )?;
                    let w3 = loader.load_wfmt_e2m3(
                        index,
                        ov,
                        &format!("{se_prefix}.w3"),
                        Mxfp8ShardMode::ColumnParallel,
                    )?;
                    owned.fuse_shared_w13_wfmt_with_fmt(&w1, &w3, 1)?
                }
            } else {
                let w1 = loader.load_fp8_block128(
                    index,
                    &format!("{se_prefix}.w1"),
                    Mxfp8ShardMode::ColumnParallel,
                )?;
                let w3 = loader.load_fp8_block128(
                    index,
                    &format!("{se_prefix}.w3"),
                    Mxfp8ShardMode::ColumnParallel,
                )?;
                owned.fuse_shared_w13_fp8(&w1, &w3)?
            };
            let w2 = load_v4_lin(
                owned,
                loader,
                index,
                wfmt_overlay,
                &format!("{se_prefix}.w2"),
                Mxfp8ShardMode::RowParallel,
                v4_dense_fmt,
            )?;
            Some(SharedExpertDenseWeights { w13, w2 })
        } else {
            None
        };
        (view, Codebook::Mcg, se)
    };

    Ok(BackboneLayerWeights {
        layer_id: lid,
        attn_mhc,
        ffn_mhc,
        wq_a,
        q_norm_w,
        wkv,
        wq_a_wkv,
        kv_norm_w,
        wq_b,
        wo_a_fp8_batched,
        wo_a_wfmt_batched,
        wo_b,
        swa_kv_cache,
        attn_sink,
        compressor,
        indexer,
        router_w_bf16,
        router_bias_f32,
        router_bias_vl_f32,
        tid2eid_i32,
        moe_bank,
        moe_codebook,
        shared_experts,
    })
}

pub(super) struct LoadedDrafter {
    pub weights: Option<DrafterWeights>,
    pub markov_embed_host: Vec<u16>,
    pub markov_head_dev: DevicePtr,
    pub confgate_cfg: Option<ConfGateConfig>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_drafter_weights(
    owned: &mut OwnedGpuMemory,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    model_dir: &Path,
    plan: &Exl3MoePlan,
    model_cfg: &ModelConfig,
    cfg_in: &EngineConfig,
    opts: &LiveEngineOptions,
    policy: &WeightLoadPolicy,
    lm_head: LinearWeight,
    v4_fp8_head_host: Option<Fp8Block128Weight>,
    dspark_noise_token_id: u32,
    n_spec: usize,
    swa_caches: &mut Vec<DevicePtr>,
) -> Result<LoadedDrafter> {
    if n_spec == 0 {
        return Ok(LoadedDrafter {
            weights: None,
            markov_embed_host: Vec::new(),
            markov_head_dev: DevicePtr::NULL,
            confgate_cfg: None,
        });
    }

    let mtp = loader.load_dsv4_mtp(index, model_dir, model_cfg, plan)?;
    let (main_proj_linear, main_proj_out_dim_local) = {
        let mp_fp8 = &mtp.main_proj_fp8;
        if policy.v4_drafter_body_fmt > 0 {
            let wfmt_w = quantize_fp8_to_wfmt(mp_fp8, policy.v4_drafter_body_fmt)?;
            let view = owned.upload_wfmt_with_fmt(&wfmt_w, policy.v4_drafter_body_fmt)?;
            let d = view.out_features;
            (LinearWeight::WfmtE2m3(view), d)
        } else {
            let view = owned.upload_fp8_block128(mp_fp8)?;
            let d = view.out_features;
            (LinearWeight::Fp8Block128(view), d)
        }
    };
    let drafter_hc_head = if !mtp.hc_head_fn.data.is_empty()
        && !mtp.hc_head_scale.data.is_empty()
        && !mtp.hc_head_base.data.is_empty()
    {
        Some(HcHeadWeights {
            fn_w: owned.upload_bytes(&mtp.hc_head_fn.data)?,
            scale: owned.upload_bytes(&mtp.hc_head_scale.data)?,
            base: owned.upload_bytes(&mtp.hc_head_base.data)?,
        })
    } else {
        None
    };
    let main_norm_w = owned.upload_bytes(&mtp.main_norm.data)?;
    let drafter_final_norm_w = owned.upload_bytes(&mtp.final_norm.data)?;
    let markov_embed_host = mtp.markov_embed.as_u16_slice()?.to_vec();
    let markov_embed_bf16 = owned.upload_bytes(&mtp.markov_embed.data)?;
    let markov_head_dev = owned.upload_bytes(&mtp.markov_head.data)?;
    if mtp.markov_head.shape.len() != 2
        || mtp.markov_head.shape[0] == 0
        || mtp.markov_head.shape[1] != crate::arena::MARKOV_RANK
    {
        return Err(EngineError::TensorMismatch {
            tensor: "markov_head.head.weight".to_owned(),
            reason: format!(
                "expected non-empty 2D [local_vocab, {}], got {:?}",
                crate::arena::MARKOV_RANK,
                mtp.markov_head.shape
            ),
        });
    }
    let (mh_rows, mh_cols) = (mtp.markov_head.shape[0], mtp.markov_head.shape[1]);
    let use_markov_int4 = std::env::var("DSV4_MARKOV_INT4")
        .map(|v| v == "1")
        .unwrap_or(false);
    let (markov_head_fp8, markov_head_scales, markov_head_is_int4) = if use_markov_int4 {
        let (int4_bytes, row_scales) = dsv4_loader::quantize_bf16_rows_to_int4_sym(
            mtp.markov_head.as_u16_slice()?,
            mh_rows,
            mh_cols,
        )?;
        let dev_w = owned.upload_bytes(&int4_bytes)?;
        let dev_sc = owned.upload_slice(&row_scales)?;
        tracing::info!(
            markov_head_rows = mh_rows,
            markov_head_cols = mh_cols,
            markov_head_int4_mib =
                ((int4_bytes.len() + row_scales.len() * 4) as f64) / (1024.0 * 1024.0),
            "quantized Stage-B L2-resident INT4 Markov head at boot"
        );
        (dev_w, dev_sc, true)
    } else {
        let (fp8_bytes, row_scales) = dsv4_loader::quantize_bf16_rows_to_fp8_e4m3fn(
            mtp.markov_head.as_u16_slice()?,
            mh_rows,
            mh_cols,
        )?;
        let dev_w = owned.upload_bytes(&fp8_bytes)?;
        let dev_sc = owned.upload_slice(&row_scales)?;
        tracing::info!(
            markov_head_rows = mh_rows,
            markov_head_cols = mh_cols,
            markov_head_fp8_mib =
                ((fp8_bytes.len() + row_scales.len() * 4) as f64) / (1024.0 * 1024.0),
            "quantized Stage-B L2-resident FP8 E4M3FN Markov head at boot"
        );
        (dev_w, dev_sc, false)
    };
    let confidence_proj_bf16 = match mtp.confidence_proj.as_ref() {
        Some(t) => Some(owned.upload_bytes(&t.data)?),
        None => None,
    };
    let head = if let Some(fp8_head) = v4_fp8_head_host {
        let wfmt_head = quantize_fp8_to_wfmt(&fp8_head, policy.v4_drafter_head_fmt)?;
        let view = owned.upload_wfmt_with_fmt(&wfmt_head, policy.v4_drafter_head_fmt)?;
        tracing::info!(
            tp_rank = policy.tp_rank,
            fmt = policy.v4_drafter_head_fmt,
            out_features = view.out_features,
            in_features = view.in_features,
            "boot-quantized private V4 Flash drafter.head"
        );
        LinearWeight::WfmtE2m3(view)
    } else {
        lm_head
    };
    let has_conf_feat_head = mtp.conf_feat_head.is_some();
    let mut cg = ConfGateConfig::default_v4_flash(cfg_in.enable_depthgate, n_spec)?;
    if let Some(ref costs) = opts.confgate_costs {
        cg.cost = costs.clone();
    }
    if let Some(ref coef) = opts.confgate_coef {
        cg.coef = coef.clone();
    }
    if let Some(scale) = opts.confgate_multi_scale {
        cg.multi_row_scale = scale;
    }
    if let Some(fixed_cap) = opts.confgate_fixed_cap {
        cg.mode = ConfGateMode::Fixed(fixed_cap);
    }
    cg.validate()?;
    tracing::info!(
        confgate_mode = ?cg.mode,
        n_spec,
        conf_feat_head_npz = has_conf_feat_head,
        confgate_costs = ?cg.cost,
        confgate_multi_scale = cg.multi_row_scale,
        confgate_coef = ?cg.coef,
        "configured DSpark confgate"
    );

    let mut d_layers = Vec::with_capacity(mtp.layers.len());
    let local_o_groups = model_cfg.local_o_groups(policy.tp_size)?;
    let heads_per_group = model_cfg.num_attention_heads / model_cfg.o_groups;
    for dl in &mtp.layers {
        let req_tensor = |key: &str| -> Result<&HostTensor> {
            dl.norms_and_mhc.get(key).ok_or_else(|| EngineError::MissingField {
                field: format!("mtp.{}.{key}", dl.mtp_idx),
            })
        };
        let (attn_fn_w, attn_bf16, attn_fn_scale) = upload_mhc_fn(
            owned,
            &req_tensor("hc_attn_fn")?.data,
            model_cfg.hidden_size,
            policy,
        )?;
        let attn_mhc = MhcWeights {
            fn_w: attn_fn_w,
            base: owned.upload_bytes(&req_tensor("hc_attn_base")?.data)?,
            scale: owned.upload_bytes(&req_tensor("hc_attn_scale")?.data)?,
            norm_w: owned.upload_bytes(&req_tensor("attn_norm.weight")?.data)?,
            fn_tp_sharded: false,
            fn_is_bf16: attn_bf16,
            fn_scale: attn_fn_scale,
        };
        let (ffn_fn_w, ffn_bf16, ffn_fn_scale) = upload_mhc_fn(
            owned,
            &req_tensor("hc_ffn_fn")?.data,
            model_cfg.hidden_size,
            policy,
        )?;
        let ffn_mhc = MhcWeights {
            fn_w: ffn_fn_w,
            base: owned.upload_bytes(&req_tensor("hc_ffn_base")?.data)?,
            scale: owned.upload_bytes(&req_tensor("hc_ffn_scale")?.data)?,
            norm_w: owned.upload_bytes(&req_tensor("ffn_norm.weight")?.data)?,
            fn_tp_sharded: false,
            fn_is_bf16: ffn_bf16,
            fn_scale: ffn_fn_scale,
        };
        let (wo_a_fp8_batched, wo_a_wfmt_batched) = if policy.v4_drafter_body_fmt > 0 {
            let wo_a_wfmt = quantize_fp8_to_wfmt(&dl.wo_a, policy.v4_drafter_body_fmt)?;
            (
                None,
                Some(owned.upload_wfmt_e2m3_batched_with_fmt(
                    &wo_a_wfmt,
                    local_o_groups,
                    model_cfg.o_lora_rank,
                    heads_per_group * model_cfg.head_dim,
                    policy.v4_drafter_body_fmt,
                )?),
            )
        } else {
            (
                Some(owned.upload_fp8_block128_batched(
                    &dl.wo_a,
                    local_o_groups,
                    model_cfg.o_lora_rank,
                    heads_per_group * model_cfg.head_dim,
                )?),
                None,
            )
        };
        let q_fn = |owned: &mut OwnedGpuMemory, w: &Fp8Block128Weight| -> Result<LinearWeight> {
            if policy.v4_drafter_body_fmt > 0 {
                let wfmt_w = quantize_fp8_to_wfmt(w, policy.v4_drafter_body_fmt)?;
                Ok(LinearWeight::WfmtE2m3(
                    owned.upload_wfmt_with_fmt(&wfmt_w, policy.v4_drafter_body_fmt)?,
                ))
            } else {
                Ok(LinearWeight::Fp8Block128(owned.upload_fp8_block128(w)?))
            }
        };
        let fuse_pair = |owned: &mut OwnedGpuMemory,
                         a: &Fp8Block128Weight,
                         b: &Fp8Block128Weight|
         -> Result<LinearWeight> {
            if policy.v4_drafter_body_fmt > 0 {
                let qa = quantize_fp8_to_wfmt(a, policy.v4_drafter_body_fmt)?;
                let qb = quantize_fp8_to_wfmt(b, policy.v4_drafter_body_fmt)?;
                owned.fuse_shared_w13_wfmt_with_fmt(&qa, &qb, policy.v4_drafter_body_fmt)
            } else {
                owned.fuse_shared_w13_fp8(a, b)
            }
        };
        let (wq_a, wkv, wq_a_wkv) = {
            let fused = fuse_pair(owned, &dl.wq_a, &dl.wkv)?;
            let wkv = q_fn(owned, &dl.wkv)?;
            let dummy = LinearWeight::Bf16 {
                ptr: DevicePtr::NULL,
                in_features: 0,
                out_features: 0,
            };
            (dummy, wkv, Some(fused))
        };
        let wq_b = q_fn(owned, &dl.wq_b)?;
        let wo_b = q_fn(owned, &dl.wo_b)?;
        let swa_kv_cache = owned.alloc_zeroed(policy.swa_layer_bytes)?;
        swa_caches.push(swa_kv_cache);
        let router_bias_f32 = owned.upload_bytes(&req_tensor("ffn.gate.bias")?.data)?;
        let w13 = fuse_pair(owned, &dl.shared_w1, &dl.shared_w3)?;
        let w2 = q_fn(owned, &dl.shared_w2)?;
        let se = SharedExpertDenseWeights { w13, w2 };
        d_layers.push(DrafterLayerWeights {
            layer_id: dl.plan_layer_idx,
            attn_mhc,
            ffn_mhc,
            wq_a,
            q_norm_w: owned.upload_bytes(&req_tensor("attn.q_norm.weight")?.data)?,
            wkv,
            wq_a_wkv,
            kv_norm_w: owned.upload_bytes(&req_tensor("attn.kv_norm.weight")?.data)?,
            wq_b,
            wo_a_fp8_batched,
            wo_a_wfmt_batched,
            wo_b,
            swa_kv_cache,
            attn_sink: owned.upload_bytes(&req_tensor("attn.attn_sink")?.data)?,
            router_w_bf16: owned.upload_bytes(&req_tensor("ffn.gate.weight")?.data)?,
            router_bias_f32,
            router_bias_vl_f32: router_bias_f32,
            moe_bank: owned.upload_moe_bank(&dl.moe_bank)?,
            moe_codebook: Codebook::Mcg,
            shared_experts: Some(se),
        });
    }

    Ok(LoadedDrafter {
        weights: Some(DrafterWeights {
            main_proj_linear,
            main_proj_out_dim_local,
            main_norm_w,
            layers: d_layers,
            final_norm_w: drafter_final_norm_w,
            hc_head: drafter_hc_head,
            head,
            markov_embed_bf16,
            markov_head_bf16: markov_head_dev,
            markov_head_fp8,
            markov_head_scales,
            markov_head_is_int4,
            confidence_proj_bf16,
            mask_token_id: dspark_noise_token_id,
        }),
        markov_embed_host,
        markov_head_dev,
        confgate_cfg: Some(cg),
    })
}
