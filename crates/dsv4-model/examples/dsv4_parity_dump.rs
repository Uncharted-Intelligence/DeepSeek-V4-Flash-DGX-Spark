// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Real-weight layer-by-layer numerical parity dumper for DeepSeek V4 Flash.
//!
//! Loads real checkpoint tensors (`embed`, `L00`, `L01`, `L02` attn/compressor/indexer,
//! `norm`, `head`), executes the exact `dsv4-exl3` + `dsv4-attn` + `dsv4-comm` GPU forward pass
//! (supporting `--tp-size 1` and `--tp-size 2`), and writes little-endian `.bin` activation dumps
//! plus a structured `manifest.json` for bit/FP32 numerical parity auditing against reference
//! implementations.

use dsv4_attn::{
    AttentionKernels, AttnWorkspaceConfig, CudaAttentionKernels, IndexerStepParams,
    SparseMlaParams, StepAttnMetadata, V4CompressorStepParams, DEFAULT_MLA_SPLIT_MAX_TOKENS,
};
use dsv4_comm::{CommBackend, NoopComm, RoceConfig, RoceOneshotComm};
use dsv4_core::{
    Codebook, DType, DevicePtr, EngineError, Exl3MoePlan, ModelConfig, Result,
    INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};
use dsv4_cuda::{CudaStream, DeviceBuffer};
use dsv4_exl3::{CudaExl3Kernels, Exl3Kernels, MoeBankView};
use dsv4_loader::{
    quantize_bf16_to_fp8_block128, ChatTokenizer, CheckpointIndex, Dsv4ChatTokenizer,
    FileWeightLoader, Fp8Block128Weight, Mxfp8ShardMode, RoutedMoeBank, WeightLoader,
};
use dsv4_model::{
    Fp8Block128BatchedView, Fp8Block128View, HcHeadWeights, LinearWeight, MhcWeights,
    SharedExpertDenseWeights,
};
use half::bf16;
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug)]
struct Args {
    model_dir: PathBuf,
    out_dir: PathBuf,
    tp_size: usize,
    tp_rank: usize,
    rendezvous: Option<String>,
    prompt: String,
    device: i32,
    roce_hcas: Vec<String>,
    roce_gid_index: Option<u32>,
}

fn parse_args() -> Result<Args> {
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut tp_size: usize = 1;
    let mut tp_rank: usize = 0;
    let mut rendezvous: Option<String> = None;
    let mut prompt = "What is 17*23?".to_owned();
    let mut device: i32 = 0;
    let mut roce_hcas: Vec<String> = Vec::new();
    let mut roce_gid_index: Option<u32> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let next_val = |flag: &str, it: &mut std::iter::Skip<std::env::Args>| -> Result<String> {
            it.next().ok_or_else(|| EngineError::Config {
                field: flag.to_owned(),
                reason: "missing flag value".to_owned(),
            })
        };
        match arg.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(next_val("--model-dir", &mut it)?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next_val("--out-dir", &mut it)?)),
            "--tp-size" => {
                tp_size = next_val("--tp-size", &mut it)?
                    .parse()
                    .map_err(|e| EngineError::Config {
                        field: "tp_size".to_owned(),
                        reason: format!("invalid usize: {e}"),
                    })?;
            }
            "--tp-rank" => {
                tp_rank = next_val("--tp-rank", &mut it)?
                    .parse()
                    .map_err(|e| EngineError::Config {
                        field: "tp_rank".to_owned(),
                        reason: format!("invalid usize: {e}"),
                    })?;
            }
            "--rendezvous" => rendezvous = Some(next_val("--rendezvous", &mut it)?),
            "--prompt" => prompt = next_val("--prompt", &mut it)?,
            "--device" => {
                device = next_val("--device", &mut it)?
                    .parse()
                    .map_err(|e| EngineError::Config {
                        field: "device".to_owned(),
                        reason: format!("invalid i32: {e}"),
                    })?;
            }
            "--roce-hcas" => {
                let raw = next_val("--roce-hcas", &mut it)?;
                roce_hcas = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
            }
            "--roce-gid-index" => {
                roce_gid_index = Some(
                    next_val("--roce-gid-index", &mut it)?
                        .parse()
                        .map_err(|e| EngineError::Config {
                            field: "roce_gid_index".to_owned(),
                            reason: format!("invalid u32: {e}"),
                        })?,
                );
            }
            other => {
                return Err(EngineError::Config {
                    field: "cli".to_owned(),
                    reason: format!("unknown flag: {other}"),
                });
            }
        }
    }

    let model_dir = model_dir.ok_or_else(|| EngineError::MissingField {
        field: "--model-dir".to_owned(),
    })?;
    let out_dir = out_dir.ok_or_else(|| EngineError::MissingField {
        field: "--out-dir".to_owned(),
    })?;
    if tp_size == 0 || tp_rank >= tp_size {
        return Err(EngineError::Topology {
            tp_size,
            tp_rank,
            reason: "require tp_size >= 1 and tp_rank < tp_size".to_owned(),
        });
    }
    if tp_size > 1 && rendezvous.is_none() {
        return Err(EngineError::MissingField {
            field: "--rendezvous (required for --tp-size > 1)".to_owned(),
        });
    }
    Ok(Args {
        model_dir,
        out_dir,
        tp_size,
        tp_rank,
        rendezvous,
        prompt,
        device,
        roce_hcas,
        roce_gid_index,
    })
}

struct OwnedMem {
    bufs: Vec<DeviceBuffer>,
}

impl OwnedMem {
    fn new() -> Self {
        Self { bufs: Vec::new() }
    }

    fn alloc_zeroed(&mut self, bytes: usize) -> Result<DevicePtr> {
        let buf = DeviceBuffer::alloc_zeroed(bytes)?;
        let ptr = buf.as_ptr();
        self.bufs.push(buf);
        Ok(ptr)
    }

    fn upload_bytes(&mut self, bytes: &[u8]) -> Result<DevicePtr> {
        let buf = DeviceBuffer::from_bytes(bytes)?;
        let ptr = buf.as_ptr();
        self.bufs.push(buf);
        Ok(ptr)
    }

    fn upload_slice<T: Copy>(&mut self, slice: &[T]) -> Result<DevicePtr> {
        let buf = DeviceBuffer::from_slice(slice)?;
        let ptr = buf.as_ptr();
        self.bufs.push(buf);
        Ok(ptr)
    }

    fn upload_fp8_opt(
        &mut self,
        wgemm: &[u8],
        marlin: &[u16],
    ) -> Result<(DevicePtr, DevicePtr)> {
        let wgemm_fp8 = if wgemm.is_empty() {
            DevicePtr::NULL
        } else {
            self.upload_bytes(wgemm)?
        };
        let marlin_scales_bf16 = if marlin.is_empty() {
            DevicePtr::NULL
        } else {
            self.upload_slice(marlin)?
        };
        Ok((wgemm_fp8, marlin_scales_bf16))
    }

    fn upload_fp8_block128(&mut self, w: &Fp8Block128Weight) -> Result<Fp8Block128View> {
        let (wgemm_fp8, marlin_scales_bf16) =
            self.upload_fp8_opt(&w.wgemm_fp8, &w.marlin_scales_bf16)?;
        Ok(Fp8Block128View {
            raw_fp8: self.upload_bytes(&w.weight.data)?,
            raw_e8m0: self.upload_bytes(&w.scale.data)?,
            wgemm_fp8,
            marlin_scales_bf16,
            out_features: w.weight.shape[0],
            in_features: w.weight.shape[1],
        })
    }

    fn upload_fp8_block128_batched(
        &mut self,
        w: &Fp8Block128Weight,
        groups: usize,
        n_per_group: usize,
        k: usize,
    ) -> Result<Fp8Block128BatchedView> {
        let (wgemm_fp8, marlin_scales_bf16) =
            self.upload_fp8_opt(&w.wgemm_fp8, &w.marlin_scales_bf16)?;
        Ok(Fp8Block128BatchedView {
            raw_fp8: self.upload_bytes(&w.weight.data)?,
            raw_e8m0: self.upload_bytes(&w.scale.data)?,
            wgemm_fp8,
            marlin_scales_bf16,
            groups,
            n_per_group,
            k,
        })
    }

    fn fuse_shared_w13_fp8(
        &mut self,
        w1: &Fp8Block128Weight,
        w3: &Fp8Block128Weight,
    ) -> Result<LinearWeight> {
        let n = w1.weight.shape[0];
        let k = w1.weight.shape[1];
        let mut combined_w = Vec::with_capacity(w1.weight.data.len() + w3.weight.data.len());
        combined_w.extend_from_slice(&w1.weight.data);
        combined_w.extend_from_slice(&w3.weight.data);
        let mut combined_s = Vec::with_capacity(w1.scale.data.len() + w3.scale.data.len());
        combined_s.extend_from_slice(&w1.scale.data);
        combined_s.extend_from_slice(&w3.scale.data);
        let (wgemm_fp8, marlin_scales_bf16) =
            if !w1.wgemm_fp8.is_empty() && !w3.wgemm_fp8.is_empty() {
                let mut g = Vec::with_capacity(w1.wgemm_fp8.len() + w3.wgemm_fp8.len());
                g.extend_from_slice(&w1.wgemm_fp8);
                g.extend_from_slice(&w3.wgemm_fp8);
                let mut ms = Vec::with_capacity(
                    w1.marlin_scales_bf16.len() + w3.marlin_scales_bf16.len(),
                );
                ms.extend_from_slice(&w1.marlin_scales_bf16);
                ms.extend_from_slice(&w3.marlin_scales_bf16);
                (self.upload_bytes(&g)?, self.upload_slice(&ms)?)
            } else {
                (DevicePtr::NULL, DevicePtr::NULL)
            };
        Ok(LinearWeight::Fp8Block128(Fp8Block128View {
            raw_fp8: self.upload_bytes(&combined_w)?,
            raw_e8m0: self.upload_bytes(&combined_s)?,
            wgemm_fp8,
            marlin_scales_bf16,
            out_features: 2 * n,
            in_features: k,
        }))
    }

    fn upload_moe_bank(&mut self, b: &RoutedMoeBank) -> Result<MoeBankView> {
        let w13_trellis = self.upload_slice(&b.w13_trellis)?;
        let w2_trellis = self.upload_slice(&b.w2_trellis)?;
        let off1 = self.upload_slice(&b.off_w1_bytes)?;
        let off3 = self.upload_slice(&b.off_w3_bytes)?;
        let off2 = self.upload_slice(&b.off_w2_bytes)?;
        let k_gu = self.upload_slice(&b.k_gu)?;
        let k_d = self.upload_slice(&b.k_d)?;
        let gu_suh = self.upload_slice(&b.w13_suh)?;
        let gu_svh = self.upload_slice(&b.w13_svh)?;
        let d_suh = self.upload_slice(&b.w2_suh)?;
        let d_svh = self.upload_slice(&b.w2_svh)?;
        let perm_i64: Vec<i64> = b.perm.iter().map(|&p| p as i64).collect();
        let perm = self.upload_slice(&perm_i64)?;
        Ok(MoeBankView {
            w13_trellis,
            w2_trellis,
            off1,
            off3,
            off2,
            k_gu,
            k_d,
            gu_suh,
            gu_svh,
            d_suh,
            d_svh,
            perm,
            num_experts: b.num_experts,
            hidden: b.hidden,
            inter_local: b.inter_local,
            has_shared_slot: b.has_shared_slot,
        })
    }
}

fn read_bf16_as_f32(stream: CudaStream, ptr: DevicePtr, elems: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; elems * 2];
    dsv4_cuda::memcpy_d2h_async(&mut raw, ptr, stream)?;
    stream.sync()?;
    let u16s: &[u16] = bytemuck::cast_slice(&raw);
    Ok(u16s
        .iter()
        .map(|&bits| bf16::from_bits(bits).to_f32())
        .collect())
}

fn read_f32(stream: CudaStream, ptr: DevicePtr, elems: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; elems];
    dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut out), ptr, stream)?;
    stream.sync()?;
    Ok(out)
}

fn read_i32(stream: CudaStream, ptr: DevicePtr, elems: usize) -> Result<Vec<i32>> {
    let mut out = vec![0i32; elems];
    dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut out), ptr, stream)?;
    stream.sync()?;
    Ok(out)
}

fn gather_bf16_rows_as_f32(
    stream: CudaStream,
    comm: &dyn CommBackend,
    local_ptr: DevicePtr,
    rows: usize,
    local_cols: usize,
    full_cols: usize,
) -> Result<Vec<f32>> {
    let local_f32 = read_bf16_as_f32(stream, local_ptr, rows * local_cols)?;
    let tp_size = comm.tp_size();
    if tp_size <= 1 {
        return Ok(local_f32);
    }
    let gather_buf = DeviceBuffer::alloc_zeroed(tp_size * rows * local_cols * 2)?;
    comm.all_gather_bytes(
        stream,
        local_ptr,
        gather_buf.as_ptr(),
        rows * local_cols * 2,
    )?;
    let mut raw = vec![0u8; tp_size * rows * local_cols * 2];
    dsv4_cuda::memcpy_d2h_async(&mut raw, gather_buf.as_ptr(), stream)?;
    stream.sync()?;
    let u16s: &[u16] = bytemuck::cast_slice(&raw);
    let mut out = vec![0f32; rows * full_cols];
    for rank in 0..tp_size {
        let col_off = rank * local_cols;
        let rank_off = rank * rows * local_cols;
        for r in 0..rows {
            let src = &u16s[rank_off + r * local_cols..rank_off + (r + 1) * local_cols];
            for (c, &bits) in src.iter().enumerate() {
                if col_off + c < full_cols {
                    out[r * full_cols + col_off + c] = bf16::from_bits(bits).to_f32();
                }
            }
        }
    }
    Ok(out)
}

fn write_bin(out_dir: &Path, filename: &str, bytes: &[u8]) -> Result<()> {
    let path = out_dir.join(filename);
    let mut file = File::create(&path).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    file.write_all(bytes).map_err(|e| EngineError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    })?;
    Ok(())
}

struct ParityDumper<'a> {
    is_rank0: bool,
    out_dir: &'a Path,
    tensors: &'a mut Map<String, Value>,
}

impl<'a> ParityDumper<'a> {
    fn f32(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<()> {
        if !self.is_rank0 {
            return Ok(());
        }
        let filename = format!("{name}.bin");
        write_bin(self.out_dir, &filename, bytemuck::cast_slice(data))?;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum_sq = 0f64;
        let mut nonfinite = 0usize;
        for &v in data {
            if !v.is_finite() {
                nonfinite += 1;
                continue;
            }
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            sum_sq += f64::from(v) * f64::from(v);
        }
        let finite_count = data.len().saturating_sub(nonfinite).max(1) as f64;
        let rms = (sum_sq / finite_count).sqrt();
        let sample: Vec<f32> = data.iter().take(16).copied().collect();
        let tail_start = data.len().saturating_sub(16);
        let sample_tail: Vec<f32> = data[tail_start..].to_vec();
        self.tensors.insert(
            name.to_owned(),
            json!({
                "file": filename,
                "dtype": "float32",
                "shape": shape,
                "numel": data.len(),
                "min": if min_v.is_finite() { json!(min_v) } else { Value::Null },
                "max": if max_v.is_finite() { json!(max_v) } else { Value::Null },
                "rms": rms,
                "nonfinite": nonfinite,
                "sample_head": sample,
                "sample_tail": sample_tail,
            }),
        );
        Ok(())
    }

    fn bf16_device(
        &mut self,
        stream: CudaStream,
        name: &str,
        shape: &[usize],
        ptr: DevicePtr,
    ) -> Result<()> {
        if !self.is_rank0 {
            return Ok(());
        }
        let elems: usize = shape.iter().product();
        let data = read_bf16_as_f32(stream, ptr, elems)?;
        self.f32(name, shape, &data)
    }

    fn i32(&mut self, name: &str, shape: &[usize], data: &[i32]) -> Result<()> {
        if !self.is_rank0 {
            return Ok(());
        }
        let filename = format!("{name}.bin");
        write_bin(self.out_dir, &filename, bytemuck::cast_slice(data))?;
        self.tensors.insert(
            name.to_owned(),
            json!({
                "file": filename,
                "dtype": "int32",
                "shape": shape,
                "numel": data.len(),
                "values_head": data.iter().take(32).copied().collect::<Vec<_>>(),
            }),
        );
        Ok(())
    }

    fn i64(&mut self, name: &str, shape: &[usize], data: &[i64]) -> Result<()> {
        if !self.is_rank0 {
            return Ok(());
        }
        let filename = format!("{name}.bin");
        write_bin(self.out_dir, &filename, bytemuck::cast_slice(data))?;
        self.tensors.insert(
            name.to_owned(),
            json!({
                "file": filename,
                "dtype": "int64",
                "shape": shape,
                "numel": data.len(),
                "values": data,
            }),
        );
        Ok(())
    }
}

struct RealLayerDense {
    attn_mhc: MhcWeights,
    ffn_mhc: MhcWeights,
    attn_sink: DevicePtr,
    q_norm_w: DevicePtr,
    kv_norm_w: DevicePtr,
    wq_a: LinearWeight,
    wkv: LinearWeight,
    wq_b: LinearWeight,
    wo_a_batched: Fp8Block128BatchedView,
    wo_b: LinearWeight,
    swa_kv_cache: DevicePtr,
}

struct RealLayerMoe {
    router_w: DevicePtr,
    router_bias: DevicePtr,
    router_bias_vl: DevicePtr,
    tid2eid_i32: DevicePtr,
    moe_bank: MoeBankView,
    shared_experts: Option<SharedExpertDenseWeights>,
}

fn run_dense_linear(
    exl3: &CudaExl3Kernels,
    stream: CudaStream,
    w: &LinearWeight,
    x_bf16: DevicePtr,
    y_bf16: DevicePtr,
    rows: usize,
) -> Result<()> {
    match w {
        LinearWeight::Fp8Block128(v) => exl3.wfmt_dense_linear(
            stream,
            0,
            v.wgemm_fp8,
            v.raw_fp8,
            v.marlin_scales_bf16,
            v.raw_e8m0,
            x_bf16,
            y_bf16,
            rows,
            v.out_features,
            v.in_features,
            DevicePtr::NULL,
        ),
        LinearWeight::WfmtE2m3(v) => exl3.wfmt_dense_linear(
            stream,
            v.fmt,
            v.wgemm_codes,
            v.wgemm_shifts,
            v.marlin_scales_bf16,
            v.raw_e8m0,
            x_bf16,
            y_bf16,
            rows,
            v.out_features,
            v.in_features,
            DevicePtr::NULL,
        ),
        LinearWeight::Bf16 {
            ptr,
            in_features,
            out_features,
        } => exl3.bf16_row_gemv(stream, x_bf16, *ptr, y_bf16, rows, *in_features, *out_features, false),
    }
}

fn load_mhc(
    owned: &mut OwnedMem,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    lid: usize,
    kind: &str,
) -> Result<MhcWeights> {
    Ok(MhcWeights {
        fn_w: owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.hc_{kind}_fn"))?
                .data,
        )?,
        base: owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.hc_{kind}_base"))?
                .data,
        )?,
        scale: owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.hc_{kind}_scale"))?
                .data,
        )?,
        norm_w: owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.{kind}_norm.weight"))?
                .data,
        )?,
        fn_tp_sharded: false,
        fn_is_bf16: false,
        fn_scale: DevicePtr::NULL,
    })
}

fn load_layer_dense(
    owned: &mut OwnedMem,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    model_cfg: &ModelConfig,
    tp_size: usize,
    lid: usize,
    swa_layer_bytes: usize,
) -> Result<RealLayerDense> {
    let attn_mhc = load_mhc(owned, loader, index, lid, "attn")?;
    let ffn_mhc = load_mhc(owned, loader, index, lid, "ffn")?;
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
    let wq_a = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
        index,
        &format!("layers.{lid}.attn.wq_a"),
        Mxfp8ShardMode::Replicated,
    )?)?);
    let wkv = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
        index,
        &format!("layers.{lid}.attn.wkv"),
        Mxfp8ShardMode::Replicated,
    )?)?);
    let wq_b = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
        index,
        &format!("layers.{lid}.attn.wq_b"),
        Mxfp8ShardMode::ColumnParallel,
    )?)?);
    let wo_a_host = loader.load_fp8_block128(
        index,
        &format!("layers.{lid}.attn.wo_a"),
        Mxfp8ShardMode::ColumnParallel,
    )?;
    let local_o_groups = model_cfg.local_o_groups(tp_size)?;
    let heads_per_group = model_cfg.num_attention_heads / model_cfg.o_groups;
    let wo_a_batched = owned.upload_fp8_block128_batched(
        &wo_a_host,
        local_o_groups,
        model_cfg.o_lora_rank,
        heads_per_group * model_cfg.head_dim,
    )?;
    let wo_b = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
        index,
        &format!("layers.{lid}.attn.wo_b"),
        Mxfp8ShardMode::RowParallel,
    )?)?);
    let swa_kv_cache = owned.alloc_zeroed(swa_layer_bytes)?;
    Ok(RealLayerDense {
        attn_mhc,
        ffn_mhc,
        attn_sink,
        q_norm_w,
        kv_norm_w,
        wq_a,
        wkv,
        wq_b,
        wo_a_batched,
        wo_b,
        swa_kv_cache,
    })
}

fn load_layer_moe(
    owned: &mut OwnedMem,
    loader: &FileWeightLoader,
    index: &CheckpointIndex,
    model_cfg: &ModelConfig,
    plan: &Exl3MoePlan,
    lid: usize,
) -> Result<RealLayerMoe> {
    let router_w = owned.upload_bytes(
        &loader
            .load_tensor(index, &format!("layers.{lid}.ffn.gate.weight"))?
            .data,
    )?;
    let (router_bias, router_bias_vl, tid2eid_i32) = if model_cfg.is_hash_moe_layer(lid) {
        let tid_host = loader.load_tensor(index, &format!("layers.{lid}.ffn.gate.tid2eid"))?;
        let tid_i64: &[i64] = bytemuck::cast_slice(&tid_host.data);
        let tid_i32: Vec<i32> = tid_i64.iter().map(|&x| x as i32).collect();
        (DevicePtr::NULL, DevicePtr::NULL, owned.upload_slice(&tid_i32)?)
    } else {
        let router_bias = owned.upload_bytes(
            &loader
                .load_tensor(index, &format!("layers.{lid}.ffn.gate.bias"))?
                .data,
        )?;
        let vl_name = format!("layers.{lid}.ffn.gate.bias_vl");
        let router_bias_vl = if index.is_tensor_available(&vl_name) {
            owned.upload_bytes(&loader.load_tensor(index, &vl_name)?.data)?
        } else {
            router_bias
        };
        (router_bias, router_bias_vl, DevicePtr::NULL)
    };
    let bank_host = loader.load_routed_moe_bank(
        index,
        plan,
        lid,
        &format!("model.layers.{lid}.mlp.experts"),
        None,
    )?;
    let moe_bank = owned.upload_moe_bank(&bank_host)?;
    let shared_experts = if model_cfg.n_shared_experts > 0 {
        let se_prefix = format!("layers.{lid}.ffn.shared_experts");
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
        let w13 = owned.fuse_shared_w13_fp8(&w1, &w3)?;
        let w2 = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
            index,
            &format!("{se_prefix}.w2"),
            Mxfp8ShardMode::RowParallel,
        )?)?);
        Some(SharedExpertDenseWeights { w13, w2 })
    } else {
        None
    };
    Ok(RealLayerMoe {
        router_w,
        router_bias,
        router_bias_vl,
        tid2eid_i32,
        moe_bank,
        shared_experts,
    })
}

fn run_shared_expert(
    exl3: &CudaExl3Kernels,
    stream: CudaStream,
    se: &SharedExpertDenseWeights,
    x_bf16: DevicePtr,
    scratch_w13_bf16: DevicePtr,
    scratch_act_bf16: DevicePtr,
    out_bf16: DevicePtr,
    rows: usize,
    swiglu_limit: f32,
) -> Result<()> {
    let inter = match &se.w13 {
        LinearWeight::Fp8Block128(v) => v.out_features / 2,
        LinearWeight::WfmtE2m3(v) => v.out_features / 2,
        LinearWeight::Bf16 { out_features, .. } => out_features / 2,
    };
    run_dense_linear(exl3, stream, &se.w13, x_bf16, scratch_w13_bf16, rows)?;
    exl3.swiglu_clamp(stream, scratch_w13_bf16, scratch_act_bf16, rows, inter, swiglu_limit)?;
    run_dense_linear(exl3, stream, &se.w2, scratch_act_bf16, out_bf16, rows)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_wo_proj(
    exl3: &CudaExl3Kernels,
    attn: &CudaAttentionKernels,
    comm: &dyn CommBackend,
    stream: CudaStream,
    dense: &RealLayerDense,
    d_o: DevicePtr,
    d_positions: DevicePtr,
    d_o_rot: DevicePtr,
    d_wo_a_out: DevicePtr,
    d_sublayer_out: DevicePtr,
    rows: usize,
    h: usize,
    local_o_groups: usize,
    heads_per_group: usize,
    compress_ratio: usize,
    tp_size: usize,
) -> Result<()> {
    attn.inv_rope_with_ratio(
        stream,
        d_o,
        d_positions,
        d_o_rot,
        rows,
        local_o_groups,
        heads_per_group,
        compress_ratio,
        false,
    )?;
    exl3.fp8_block128_batched_linear(
        stream,
        dense.wo_a_batched.wgemm_fp8,
        dense.wo_a_batched.raw_fp8,
        dense.wo_a_batched.marlin_scales_bf16,
        dense.wo_a_batched.raw_e8m0,
        d_o_rot,
        d_wo_a_out,
        rows,
        dense.wo_a_batched.groups,
        dense.wo_a_batched.n_per_group,
        dense.wo_a_batched.k,
        DevicePtr::NULL,
    )?;
    run_dense_linear(exl3, stream, &dense.wo_b, d_wo_a_out, d_sublayer_out, rows)?;
    if tp_size > 1 {
        comm.all_reduce_inplace(stream, d_sublayer_out, rows * h, DType::Bf16)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_moe_layer(
    exl3: &CudaExl3Kernels,
    comm: &dyn CommBackend,
    stream: CudaStream,
    model_cfg: &ModelConfig,
    lid: usize,
    moe: &RealLayerMoe,
    d_layer_in: DevicePtr,
    d_input_ids: DevicePtr,
    d_router_ids: DevicePtr,
    d_router_weights: DevicePtr,
    d_padding_mask: DevicePtr,
    d_se_w13: DevicePtr,
    d_se_act: DevicePtr,
    d_shared_out: DevicePtr,
    d_sublayer_out: DevicePtr,
    rows: usize,
    topk_experts: usize,
    tp_size: usize,
) -> Result<(Vec<i32>, Vec<f32>)> {
    let h = model_cfg.hidden_size;
    if model_cfg.is_hash_moe_layer(lid) {
        exl3.router_hash_gather(
            stream,
            d_layer_in,
            moe.router_w,
            d_input_ids,
            moe.tid2eid_i32,
            rows,
            h,
            model_cfg.vocab_size,
            model_cfg.n_routed_experts,
            topk_experts,
            model_cfg.routed_scaling_factor,
            d_router_ids,
            d_router_weights,
        )?;
    } else {
        exl3.router_topk(
            stream,
            d_layer_in,
            moe.router_w,
            moe.router_bias,
            moe.router_bias_vl,
            d_input_ids,
            d_router_ids,
            d_router_weights,
            rows,
            model_cfg.n_routed_experts,
            h,
            topk_experts,
            model_cfg.routed_scaling_factor,
        )?;
    }
    let r_ids = read_i32(stream, d_router_ids, rows * topk_experts)?;
    let r_wts = read_f32(stream, d_router_weights, rows * topk_experts)?;
    let add_in = if let Some(ref se) = moe.shared_experts {
        run_shared_expert(
            exl3,
            stream,
            se,
            d_layer_in,
            d_se_w13,
            d_se_act,
            d_shared_out,
            rows,
            model_cfg.swiglu_limit,
        )?;
        d_shared_out
    } else {
        DevicePtr::NULL
    };
    exl3.moe_prep_and_grouped_pipe_v4(
        stream,
        d_layer_in,
        d_router_ids,
        d_router_weights,
        d_padding_mask,
        &moe.moe_bank,
        d_sublayer_out,
        add_in,
        rows,
        topk_experts,
        model_cfg.swiglu_limit,
        false,
        0,
        Codebook::Mcg,
    )?;
    if tp_size > 1 {
        comm.all_reduce_inplace(stream, d_sublayer_out, rows * h, DType::Bf16)?;
    }
    Ok((r_ids, r_wts))
}

fn router_summary(rows: usize, topk: usize, ids: &[i32], weights: &[f32]) -> Value {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut pairs = Vec::with_capacity(topk);
        for k in 0..topk {
            pairs.push(json!([ids[r * topk + k], weights[r * topk + k]]));
        }
        out.push(Value::Array(pairs));
    }
    Value::Array(out)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let is_rank0 = args.tp_rank == 0;
    if is_rank0 {
        fs::create_dir_all(&args.out_dir).map_err(|e| EngineError::Io {
            path: args.out_dir.display().to_string(),
            reason: e.to_string(),
        })?;
    }

    dsv4_cuda::set_device(args.device)?;
    let stream = CudaStream::create()?;

    let loader = FileWeightLoader::new(args.tp_size, args.tp_rank)?;
    let model_cfg = loader.load_config(&args.model_dir)?;
    let plan = loader.load_exl3_plan(&args.model_dir, &model_cfg)?;
    let index = CheckpointIndex::open(&args.model_dir)?;
    let tokenizer = Dsv4ChatTokenizer::from_model_dir(&args.model_dir)?;

    let token_ids_u32 = tokenizer.encode_chat(
        &[json!({"role": "user", "content": args.prompt})],
        false,
        true,
    )?;
    let rows = token_ids_u32.len();
    if rows == 0 {
        return Err(EngineError::Config {
            field: "prompt".to_owned(),
            reason: "tokenized prompt is empty".to_owned(),
        });
    }
    let token_ids_i64: Vec<i64> = token_ids_u32.iter().map(|&t| i64::from(t)).collect();
    let positions_i64: Vec<i64> = (0..rows as i64).collect();

    let h = model_cfg.hidden_size;
    let hc_mult = model_cfg.hc_mult;
    let eps = model_cfg.rms_norm_eps as f32;
    let hc_eps = model_cfg.hc_eps as f32;
    let hc_post_alpha = model_cfg.hc_post_alpha;
    let sinkhorn_iters = model_cfg.hc_sinkhorn_iters;
    let local_heads = model_cfg.local_attention_heads(args.tp_size)?;
    let local_o_groups = model_cfg.local_o_groups(args.tp_size)?;
    let heads_per_group = model_cfg.num_attention_heads / model_cfg.o_groups;
    let local_vocab = model_cfg.vocab_size.div_ceil(args.tp_size);
    let topk_experts = model_cfg.num_experts_per_tok;

    let comm: Arc<dyn CommBackend> = if args.tp_size > 1 {
        let mut roce_cfg = RoceConfig::new(
            args.tp_size,
            args.tp_rank,
            args.rendezvous.clone().expect("validated"),
        );
        roce_cfg.hca_names = args.roce_hcas.clone();
        roce_cfg.gid_index = args.roce_gid_index;
        roce_cfg.bootstrap_timeout = std::time::Duration::from_secs(60);
        roce_cfg.max_bytes = (rows * h * 2).max(dsv4_comm::DEFAULT_MAX_BYTES);
        roce_cfg.max_gather_bytes = (rows * local_vocab.max(local_heads * model_cfg.head_dim) * 2)
            .max(dsv4_comm::DEFAULT_MAX_GATHER_BYTES);
        Arc::new(RoceOneshotComm::new(&roce_cfg)?)
    } else {
        Arc::new(NoopComm)
    };

    let mut exl3 = CudaExl3Kernels::for_dsv4_flash(args.device, args.tp_size)?;
    exl3.set_image_sentinel_lo(model_cfg.image_token_id);

    let max_model_len = rows.next_power_of_two().max(4096);
    let attn_cfg = AttnWorkspaceConfig::from_model_config(
        &model_cfg,
        args.tp_size,
        rows.max(64),
        1,
        max_model_len,
    )?;
    let attn = CudaAttentionKernels::new(attn_cfg)?;
    attn.reserve_indexer_scratch(rows.max(64), max_model_len, 1)?;

    let mut owned = OwnedMem::new();
    let swa_pages = (rows + model_cfg.sliding_window + 16)
        .div_ceil(SWA_PAGE_TOKENS)
        .next_power_of_two()
        .max(8);
    let swa_layer_bytes = swa_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN;
    let l2_cr = model_cfg.compress_ratio(2);
    let l2_coff = if l2_cr == 4 { 2 } else { 1 };
    let state_ring_cap = rows.next_power_of_two().max(8);
    let state_ring_bytes = state_ring_cap * (2 * l2_coff * model_cfg.head_dim) * 4;
    let idx_state_ring_bytes = state_ring_cap * (2 * 2 * model_cfg.index_head_dim) * 4;

    let embed_tokens = owned.upload_bytes(&loader.load_tensor(&index, "embed.weight")?.data)?;
    let final_norm_w = owned.upload_bytes(&loader.load_tensor(&index, "norm.weight")?.data)?;
    let hc_head = if index.is_tensor_available("hc_head_fn") {
        Some(HcHeadWeights {
            fn_w: owned.upload_bytes(&loader.load_tensor(&index, "hc_head_fn")?.data)?,
            scale: owned.upload_bytes(&loader.load_tensor(&index, "hc_head_scale")?.data)?,
            base: owned.upload_bytes(&loader.load_tensor(&index, "hc_head_base")?.data)?,
        })
    } else {
        None
    };

    let head_slice = loader.load_tensor_tp_slice(&index, "head.weight", Some(0))?;
    let head_out = head_slice.shape[0];
    let head_in = head_slice.shape[1];
    let lm_head = if head_out % 128 == 0 && head_in % 128 == 0 {
        let fp8_head = quantize_bf16_to_fp8_block128(&head_slice.data, head_out, head_in)?;
        LinearWeight::Fp8Block128(owned.upload_fp8_block128(&fp8_head)?)
    } else {
        LinearWeight::Bf16 {
            ptr: owned.upload_bytes(&head_slice.data)?,
            in_features: head_in,
            out_features: head_out,
        }
    };

    let l0_dense = load_layer_dense(&mut owned, &loader, &index, &model_cfg, args.tp_size, 0, swa_layer_bytes)?;
    let l0_moe = load_layer_moe(&mut owned, &loader, &index, &model_cfg, &plan, 0)?;

    let l1_dense = load_layer_dense(&mut owned, &loader, &index, &model_cfg, args.tp_size, 1, swa_layer_bytes)?;
    let l1_moe = load_layer_moe(&mut owned, &loader, &index, &model_cfg, &plan, 1)?;

    let l2_dense = load_layer_dense(&mut owned, &loader, &index, &model_cfg, args.tp_size, 2, swa_layer_bytes)?;
    let l2_comp_wkv = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.compressor.wkv.weight")?
            .data,
    )?;
    let l2_comp_wgate = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.compressor.wgate.weight")?
            .data,
    )?;
    let l2_comp_ape = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.compressor.ape")?
            .data,
    )?;
    let l2_comp_norm = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.compressor.norm.weight")?
            .data,
    )?;
    let l2_idx_weights_proj = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.indexer.weights_proj.weight")?
            .data,
    )?;
    let l2_idx_wq_b = LinearWeight::Fp8Block128(owned.upload_fp8_block128(&loader.load_fp8_block128(
        &index,
        "layers.2.attn.indexer.wq_b",
        Mxfp8ShardMode::Replicated,
    )?)?);
    let l2_idx_comp_wkv = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.indexer.compressor.wkv.weight")?
            .data,
    )?;
    let l2_idx_comp_wgate = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.indexer.compressor.wgate.weight")?
            .data,
    )?;
    let l2_idx_comp_ape = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.indexer.compressor.ape")?
            .data,
    )?;
    let l2_idx_comp_norm = owned.upload_bytes(
        &loader
            .load_tensor(&index, "layers.2.attn.indexer.compressor.norm.weight")?
            .data,
    )?;

    let l2_page_tokens = SWA_PAGE_TOKENS.div_ceil(l2_cr.max(1));
    let l2_num_pages = rows.div_ceil(SWA_PAGE_TOKENS).max(4);
    let l2_kv_page_bytes = l2_page_tokens * SWA_KV_BYTES_PER_TOKEN;
    let l2_idx_page_bytes = l2_page_tokens * INDEXER_K_BYTES_PER_ROW;
    let l2_cmp_kv_cache = owned.alloc_zeroed(l2_num_pages * l2_kv_page_bytes)?;
    let l2_idx_k_cache = owned.alloc_zeroed(l2_num_pages * l2_idx_page_bytes)?;
    let l2_state_ring = owned.alloc_zeroed(state_ring_bytes)?;
    let l2_idx_state_ring = owned.alloc_zeroed(idx_state_ring_bytes)?;

    let max_blocks = max_model_len.div_ceil(SWA_PAGE_TOKENS);
    let swa_bt: Vec<i32> = (0..max_blocks).map(|b| (b % swa_pages) as i32).collect();
    let cmp_bt: Vec<i32> = (0..max_blocks).map(|b| (b.min(l2_num_pages - 1)) as i32).collect();
    let swa_slots: Vec<i64> = (0..rows)
        .map(|p| (p % (swa_pages * SWA_PAGE_TOKENS)) as i64)
        .collect();
    let cmp_slots: Vec<i64> = (0..rows)
        .map(|p| {
            if l2_cr > 0 && (p + 1) % l2_cr == 0 {
                let blk = p / SWA_PAGE_TOKENS;
                let state_in_blk = (p % SWA_PAGE_TOKENS) / l2_cr;
                (blk * l2_page_tokens + state_in_blk) as i64
            } else {
                -1i64
            }
        })
        .collect();
    let token_to_req = vec![0i32; rows];
    let padding_mask = vec![0u8; rows];
    let cu_seqlens_q = [0i32, rows as i32];
    let seq_lens = [rows as i32];

    let d_input_ids = owned.upload_bytes(bytemuck::cast_slice(&token_ids_i64))?;
    let d_positions = owned.upload_bytes(bytemuck::cast_slice(&positions_i64))?;
    let d_swa_slots = owned.upload_bytes(bytemuck::cast_slice(&swa_slots))?;
    let d_cmp_slots = owned.upload_bytes(bytemuck::cast_slice(&cmp_slots))?;
    let d_token_to_req = owned.upload_bytes(bytemuck::cast_slice(&token_to_req))?;
    let d_padding_mask = owned.upload_bytes(&padding_mask)?;
    let d_cu_seqlens_q = owned.upload_bytes(bytemuck::cast_slice(&cu_seqlens_q))?;
    let d_seq_lens = owned.upload_bytes(bytemuck::cast_slice(&seq_lens))?;
    let d_swa_bt = owned.upload_bytes(bytemuck::cast_slice(&swa_bt))?;
    let d_cmp_bt = owned.upload_bytes(bytemuck::cast_slice(&cmp_bt))?;

    // Activation scratch buffers.
    let d_embed_out = owned.alloc_zeroed(rows * h * 2)?;
    let mut res_cur = owned.alloc_zeroed(rows * hc_mult * h * 2)?;
    let mut res_next = owned.alloc_zeroed(rows * hc_mult * h * 2)?;
    let d_res_tmp = owned.alloc_zeroed(rows * hc_mult * h * 2)?;
    let mut pre_cur = owned.alloc_zeroed(rows * hc_mult * 4)?;
    let mut pre_next = owned.alloc_zeroed(rows * hc_mult * 4)?;
    let mut post_cur = owned.alloc_zeroed(rows * hc_mult * 4)?;
    let mut post_next = owned.alloc_zeroed(rows * hc_mult * 4)?;
    let mut comb_cur = owned.alloc_zeroed(rows * hc_mult * hc_mult * 4)?;
    let mut comb_next = owned.alloc_zeroed(rows * hc_mult * hc_mult * 4)?;
    let d_layer_in = owned.alloc_zeroed(rows * h * 2)?;
    let d_sublayer_out = owned.alloc_zeroed(rows * h * 2)?;
    let d_shared_out = owned.alloc_zeroed(rows * h * 2)?;
    let se_inter_local = model_cfg.n_shared_experts.max(1) * model_cfg.moe_intermediate_size / args.tp_size.max(1);
    let d_se_w13 = owned.alloc_zeroed(rows * 2 * se_inter_local.max(h) * 2)?;
    let d_se_act = owned.alloc_zeroed(rows * se_inter_local.max(h) * 2)?;
    let d_final_hidden = owned.alloc_zeroed(rows * h * 2)?;
    let d_lm_logits = owned.alloc_zeroed(rows * local_vocab * 2)?;

    let d_qr = owned.alloc_zeroed(rows * model_cfg.q_lora_rank * 2)?;
    let d_qr_normed = owned.alloc_zeroed(rows * model_cfg.q_lora_rank * 2)?;
    let d_kv_latent = owned.alloc_zeroed(rows * model_cfg.head_dim * 2)?;
    let d_kv_normed = owned.alloc_zeroed(rows * model_cfg.head_dim * 2)?;
    let d_q = owned.alloc_zeroed(rows * local_heads * model_cfg.head_dim * 2)?;
    let d_o = owned.alloc_zeroed(rows * local_heads * model_cfg.head_dim * 2)?;
    let d_o_rot = owned.alloc_zeroed(rows * local_heads * model_cfg.head_dim * 2)?;
    let d_wo_a_out = owned.alloc_zeroed(rows * local_o_groups * model_cfg.o_lora_rank * 2)?;

    let d_router_ids = owned.alloc_zeroed(rows * topk_experts * 4)?;
    let d_router_weights = owned.alloc_zeroed(rows * topk_experts * 4)?;

    let d_comp_latent_f32 = owned.alloc_zeroed(rows * l2_coff * model_cfg.head_dim * 4)?;
    let d_comp_gate_f32 = owned.alloc_zeroed(rows * l2_coff * model_cfg.head_dim * 4)?;
    let d_comp_pre_rope_bf16 = owned.alloc_zeroed(rows * model_cfg.head_dim * 2)?;
    let d_idx_comp_latent_f32 = owned.alloc_zeroed(rows * 2 * model_cfg.index_head_dim * 4)?;
    let d_idx_comp_gate_f32 = owned.alloc_zeroed(rows * 2 * model_cfg.index_head_dim * 4)?;
    let d_idx_comp_pre_rope_bf16 = owned.alloc_zeroed(rows * model_cfg.index_head_dim * 2)?;
    let d_idx_weights_bf16 = owned.alloc_zeroed(rows * model_cfg.index_n_heads * 2)?;
    let d_idx_weights_f32 = owned.alloc_zeroed(rows * model_cfg.index_n_heads * 4)?;
    let d_idx_q_bf16 =
        owned.alloc_zeroed(rows * model_cfg.index_n_heads * model_cfg.index_head_dim * 2)?;
    let d_idx_q_fp8 = owned.alloc_zeroed(rows * model_cfg.index_n_heads * model_cfg.index_head_dim)?;
    let d_topk_indices = owned.alloc_zeroed(rows * model_cfg.index_topk * 4)?;

    let step_meta = StepAttnMetadata {
        num_tokens: rows,
        num_reqs: 1,
        is_causal: true,
        cu_seqlens_q: d_cu_seqlens_q,
        seq_lens: d_seq_lens,
        block_tables: d_swa_bt,
        slot_mapping: d_swa_slots,
        candidate_blocks: DevicePtr::NULL,
    };
    attn.build_batched_swa_metadata(stream, &step_meta)?;

    let mut tensors = Map::new();
    let mut dumper = ParityDumper {
        is_rank0,
        out_dir: &args.out_dir,
        tensors: &mut tensors,
    };
    dumper.i64("token_ids", &[rows], &token_ids_i64)?;

    // 1. Embedding + L00 entry.
    exl3.embed_lookup_i64(
        stream,
        d_input_ids,
        embed_tokens,
        d_embed_out,
        rows,
        h,
        model_cfg.vocab_size,
    )?;
    dumper.bf16_device(stream, "embed", &[rows, h], d_embed_out)?;

    exl3.mhc_broadcast_input(stream, d_embed_out, res_cur, rows, hc_mult, h)?;
    exl3.rms_norm(
        stream,
        d_embed_out,
        l0_dense.attn_mhc.norm_w,
        d_layer_in,
        rows,
        h,
        eps,
    )?;
    dumper.bf16_device(stream, "l0_attn_in", &[rows, h], d_layer_in)?;

    exl3.mhc_compute_mixes(
        stream,
        res_cur,
        l0_dense.attn_mhc.fn_w,
        l0_dense.attn_mhc.scale,
        l0_dense.attn_mhc.base,
        pre_cur,
        post_cur,
        comb_cur,
        rows,
        h,
        hc_mult,
        eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    )?;
    let l0_pre = read_f32(stream, pre_cur, rows * hc_mult)?;
    let l0_post = read_f32(stream, post_cur, rows * hc_mult)?;
    let l0_comb = read_f32(stream, comb_cur, rows * hc_mult * hc_mult)?;
    dumper.f32("l0_mhc_attn_pre", &[rows, hc_mult], &l0_pre)?;
    dumper.f32("l0_mhc_attn_post", &[rows, hc_mult], &l0_post)?;
    dumper.f32("l0_mhc_attn_comb", &[rows, hc_mult, hc_mult], &l0_comb)?;

    // 2. L00 Attention (`cr = 0`, SWA-only, causal).
    run_dense_linear(&exl3, stream, &l0_dense.wq_a, d_layer_in, d_qr, rows)?;
    run_dense_linear(&exl3, stream, &l0_dense.wkv, d_layer_in, d_kv_latent, rows)?;
    exl3.rms_norm(stream, d_qr, l0_dense.q_norm_w, d_qr_normed, rows, model_cfg.q_lora_rank, eps)?;
    exl3.rms_norm(stream, d_kv_latent, l0_dense.kv_norm_w, d_kv_normed, rows, model_cfg.head_dim, eps)?;
    dumper.bf16_device(stream, "l0_qr_normed", &[rows, model_cfg.q_lora_rank], d_qr_normed)?;
    dumper.bf16_device(stream, "l0_kv_normed", &[rows, model_cfg.head_dim], d_kv_normed)?;

    run_dense_linear(&exl3, stream, &l0_dense.wq_b, d_qr_normed, d_q, rows)?;
    let l0_q_pre = gather_bf16_rows_as_f32(
        stream,
        comm.as_ref(),
        d_q,
        rows,
        local_heads * model_cfg.head_dim,
        model_cfg.num_attention_heads * model_cfg.head_dim,
    )?;
    dumper.f32(
        "l0_q_pre_rope",
        &[rows, model_cfg.num_attention_heads, model_cfg.head_dim],
        &l0_q_pre,
    )?;

    attn.rope_and_quant_swa_kv(
        stream,
        d_q,
        d_kv_normed,
        d_positions,
        l0_dense.swa_kv_cache,
        &step_meta,
        0,
    )?;
    let l0_q_post = gather_bf16_rows_as_f32(
        stream,
        comm.as_ref(),
        d_q,
        rows,
        local_heads * model_cfg.head_dim,
        model_cfg.num_attention_heads * model_cfg.head_dim,
    )?;
    dumper.f32(
        "l0_q",
        &[rows, model_cfg.num_attention_heads, model_cfg.head_dim],
        &l0_q_post,
    )?;

    let attn_wcfg = attn.config().clone();
    let num_splits = if rows <= DEFAULT_MLA_SPLIT_MAX_TOKENS {
        attn_wcfg.mla_decode_splits
    } else {
        1
    };
    let bmm1_scale = (attn_wcfg.head_dim as f32).powf(-0.5);

    attn.sparse_mla_forward(
        stream,
        &SparseMlaParams {
            q: d_q,
            swa_kv_cache: l0_dense.swa_kv_cache,
            swa_indices: attn.swa_indices_ptr(),
            swa_lens: attn.swa_lens_ptr(),
            swa_stride: attn_wcfg.swa_width(),
            swa_page_tokens: attn_wcfg.page_tokens,
            swa_page_stride_bytes: attn_wcfg.kv_page_stride_bytes,
            cmp_kv_cache: DevicePtr::NULL,
            cmp_indices: DevicePtr::NULL,
            cmp_block_table: DevicePtr::NULL,
            token_to_req: attn.token_to_req_ptr(),
            cmp_stride: 0,
            cmp_bt_stride: attn_wcfg.block_table_stride,
            cmp_page_tokens: attn_wcfg.page_tokens,
            cmp_page_stride_bytes: attn_wcfg.kv_page_stride_bytes,
            cmp_indices_are_global: false,
            attn_sink: l0_dense.attn_sink,
            out_o: d_o,
            num_tokens: rows,
            local_heads,
            num_splits,
            bmm1_scale,
        },
    )?;
    let l0_attn_out = gather_bf16_rows_as_f32(
        stream,
        comm.as_ref(),
        d_o,
        rows,
        local_heads * model_cfg.head_dim,
        model_cfg.num_attention_heads * model_cfg.head_dim,
    )?;
    dumper.f32(
        "l0_attn_out",
        &[rows, model_cfg.num_attention_heads, model_cfg.head_dim],
        &l0_attn_out,
    )?;

    run_wo_proj(
        &exl3,
        &attn,
        comm.as_ref(),
        stream,
        &l0_dense,
        d_o,
        d_positions,
        d_o_rot,
        d_wo_a_out,
        d_sublayer_out,
        rows,
        h,
        local_o_groups,
        heads_per_group,
        0,
        args.tp_size,
    )?;
    dumper.bf16_device(stream, "l0_o_proj", &[rows, h], d_sublayer_out)?;

    // 3. L00 Attn -> FFN mHC boundary.
    exl3.mhc_post_collapse_norm(
        stream,
        d_sublayer_out,
        res_cur,
        comb_cur,
        post_cur,
        pre_cur,
        l0_dense.ffn_mhc.norm_w,
        res_next,
        d_layer_in,
        rows,
        h,
        eps,
    )?;
    dumper.bf16_device(stream, "l0_post_attn_res", &[rows, hc_mult, h], res_next)?;
    dumper.bf16_device(stream, "l0_ffn_in", &[rows, h], d_layer_in)?;

    exl3.mhc_compute_mixes(
        stream,
        res_next,
        l0_dense.ffn_mhc.fn_w,
        l0_dense.ffn_mhc.scale,
        l0_dense.ffn_mhc.base,
        pre_next,
        post_next,
        comb_next,
        rows,
        h,
        hc_mult,
        eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    )?;
    std::mem::swap(&mut res_cur, &mut res_next);
    std::mem::swap(&mut comb_cur, &mut comb_next);
    std::mem::swap(&mut post_cur, &mut post_next);
    std::mem::swap(&mut pre_cur, &mut pre_next);

    // 4. L00 Router + MoE.
    let (l0_r_ids, l0_r_wts) = run_moe_layer(
        &exl3,
        comm.as_ref(),
        stream,
        &model_cfg,
        0,
        &l0_moe,
        d_layer_in,
        d_input_ids,
        d_router_ids,
        d_router_weights,
        d_padding_mask,
        d_se_w13,
        d_se_act,
        d_shared_out,
        d_sublayer_out,
        rows,
        topk_experts,
        args.tp_size,
    )?;
    dumper.i32("l0_router_ids", &[rows, topk_experts], &l0_r_ids)?;
    dumper.f32("l0_router_weights", &[rows, topk_experts], &l0_r_wts)?;
    dumper.bf16_device(stream, "l0_moe_out", &[rows, h], d_sublayer_out)?;

    // 5. L00 FFN -> L01 transition (`res_next`) + `hc_head_collapse` / `lm_head` probe.
    exl3.mhc_post_collapse_norm(
        stream,
        d_sublayer_out,
        res_cur,
        comb_cur,
        post_cur,
        pre_cur,
        l1_dense.attn_mhc.norm_w,
        res_next,
        d_layer_in,
        rows,
        h,
        eps,
    )?;
    dumper.bf16_device(stream, "l0_post_ffn_res", &[rows, hc_mult, h], res_next)?;

    if let Some(ref hch) = hc_head {
        exl3.mhc_head_collapse(
            stream,
            res_next,
            hch.fn_w,
            hch.scale,
            hch.base,
            d_res_tmp,
            rows,
            h,
            hc_mult,
            eps,
            hc_eps,
        )?;
        exl3.rms_norm(stream, d_res_tmp, final_norm_w, d_final_hidden, rows, h, eps)?;
    } else {
        exl3.mhc_post_collapse_norm(
            stream,
            d_sublayer_out,
            res_cur,
            comb_cur,
            post_cur,
            pre_cur,
            final_norm_w,
            d_res_tmp,
            d_final_hidden,
            rows,
            h,
            eps,
        )?;
    }
    dumper.bf16_device(stream, "lm_head_hidden", &[rows, h], d_final_hidden)?;
    run_dense_linear(&exl3, stream, &lm_head, d_final_hidden, d_lm_logits, rows)?;
    let lm_logits_f32 = gather_bf16_rows_as_f32(
        stream,
        comm.as_ref(),
        d_lm_logits,
        rows,
        local_vocab,
        model_cfg.vocab_size,
    )?;
    dumper.f32("lm_head_logits", &[rows, model_cfg.vocab_size], &lm_logits_f32)?;

    let last_logits = &lm_logits_f32[(rows - 1) * model_cfg.vocab_size..rows * model_cfg.vocab_size];
    let mut ranked: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let lm_head_top10_last: Vec<Value> = ranked
        .into_iter()
        .take(10)
        .map(|(tid, val)| {
            let text = tokenizer
                .decode_tokens(&[tid as u32])
                .unwrap_or_else(|_| format!("token_id:{tid}"));
            json!({"token_id": tid, "logit": val, "text": text})
        })
        .collect();

    // 6. L01 Full Real Layer.
    std::mem::swap(&mut res_cur, &mut res_next);
    exl3.mhc_compute_mixes(
        stream,
        res_cur,
        l1_dense.attn_mhc.fn_w,
        l1_dense.attn_mhc.scale,
        l1_dense.attn_mhc.base,
        pre_cur,
        post_cur,
        comb_cur,
        rows,
        h,
        hc_mult,
        eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    )?;
    run_dense_linear(&exl3, stream, &l1_dense.wq_a, d_layer_in, d_qr, rows)?;
    run_dense_linear(&exl3, stream, &l1_dense.wkv, d_layer_in, d_kv_latent, rows)?;
    exl3.rms_norm(stream, d_qr, l1_dense.q_norm_w, d_qr_normed, rows, model_cfg.q_lora_rank, eps)?;
    exl3.rms_norm(stream, d_kv_latent, l1_dense.kv_norm_w, d_kv_normed, rows, model_cfg.head_dim, eps)?;
    run_dense_linear(&exl3, stream, &l1_dense.wq_b, d_qr_normed, d_q, rows)?;
    attn.rope_and_quant_swa_kv(stream, d_q, d_kv_normed, d_positions, l1_dense.swa_kv_cache, &step_meta, 0)?;
    attn.sparse_mla_forward(
        stream,
        &SparseMlaParams {
            q: d_q,
            swa_kv_cache: l1_dense.swa_kv_cache,
            swa_indices: attn.swa_indices_ptr(),
            swa_lens: attn.swa_lens_ptr(),
            swa_stride: attn_wcfg.swa_width(),
            swa_page_tokens: attn_wcfg.page_tokens,
            swa_page_stride_bytes: attn_wcfg.kv_page_stride_bytes,
            cmp_kv_cache: DevicePtr::NULL,
            cmp_indices: DevicePtr::NULL,
            cmp_block_table: DevicePtr::NULL,
            token_to_req: attn.token_to_req_ptr(),
            cmp_stride: 0,
            cmp_bt_stride: attn_wcfg.block_table_stride,
            cmp_page_tokens: attn_wcfg.page_tokens,
            cmp_page_stride_bytes: attn_wcfg.kv_page_stride_bytes,
            cmp_indices_are_global: false,
            attn_sink: l1_dense.attn_sink,
            out_o: d_o,
            num_tokens: rows,
            local_heads,
            num_splits,
            bmm1_scale,
        },
    )?;
    run_wo_proj(
        &exl3,
        &attn,
        comm.as_ref(),
        stream,
        &l1_dense,
        d_o,
        d_positions,
        d_o_rot,
        d_wo_a_out,
        d_sublayer_out,
        rows,
        h,
        local_o_groups,
        heads_per_group,
        0,
        args.tp_size,
    )?;
    dumper.bf16_device(stream, "l1_o_proj", &[rows, h], d_sublayer_out)?;

    exl3.mhc_post_collapse_norm(
        stream,
        d_sublayer_out,
        res_cur,
        comb_cur,
        post_cur,
        pre_cur,
        l1_dense.ffn_mhc.norm_w,
        res_next,
        d_layer_in,
        rows,
        h,
        eps,
    )?;
    exl3.mhc_compute_mixes(
        stream,
        res_next,
        l1_dense.ffn_mhc.fn_w,
        l1_dense.ffn_mhc.scale,
        l1_dense.ffn_mhc.base,
        pre_next,
        post_next,
        comb_next,
        rows,
        h,
        hc_mult,
        eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    )?;
    std::mem::swap(&mut res_cur, &mut res_next);
    std::mem::swap(&mut comb_cur, &mut comb_next);
    std::mem::swap(&mut post_cur, &mut post_next);
    std::mem::swap(&mut pre_cur, &mut pre_next);

    let (l1_r_ids, l1_r_wts) = run_moe_layer(
        &exl3,
        comm.as_ref(),
        stream,
        &model_cfg,
        1,
        &l1_moe,
        d_layer_in,
        d_input_ids,
        d_router_ids,
        d_router_weights,
        d_padding_mask,
        d_se_w13,
        d_se_act,
        d_shared_out,
        d_sublayer_out,
        rows,
        topk_experts,
        args.tp_size,
    )?;
    dumper.bf16_device(stream, "l1_moe_out", &[rows, h], d_sublayer_out)?;

    exl3.mhc_post_collapse_norm(
        stream,
        d_sublayer_out,
        res_cur,
        comb_cur,
        post_cur,
        pre_cur,
        l2_dense.attn_mhc.norm_w,
        res_next,
        d_layer_in,
        rows,
        h,
        eps,
    )?;
    dumper.bf16_device(stream, "l2_attn_in", &[rows, h], d_layer_in)?;

    // 7. L02 Attention + V4 Flash Compressor + Sparse Indexer.
    run_dense_linear(&exl3, stream, &l2_dense.wq_a, d_layer_in, d_qr, rows)?;
    run_dense_linear(&exl3, stream, &l2_dense.wkv, d_layer_in, d_kv_latent, rows)?;
    exl3.rms_norm(stream, d_qr, l2_dense.q_norm_w, d_qr_normed, rows, model_cfg.q_lora_rank, eps)?;
    exl3.rms_norm(stream, d_kv_latent, l2_dense.kv_norm_w, d_kv_normed, rows, model_cfg.head_dim, eps)?;

    exl3.bf16_row_gemv(
        stream,
        d_layer_in,
        l2_comp_wkv,
        d_comp_latent_f32,
        rows,
        h,
        l2_coff * model_cfg.head_dim,
        true,
    )?;
    exl3.bf16_row_gemv(
        stream,
        d_layer_in,
        l2_comp_wgate,
        d_comp_gate_f32,
        rows,
        h,
        l2_coff * model_cfg.head_dim,
        true,
    )?;
    exl3.bf16_row_gemv(
        stream,
        d_layer_in,
        l2_idx_weights_proj,
        d_idx_weights_bf16,
        rows,
        h,
        model_cfg.index_n_heads,
        false,
    )?;
    run_dense_linear(&exl3, stream, &l2_dense.wq_b, d_qr_normed, d_q, rows)?;

    attn.rope_and_quant_swa_kv(stream, d_q, d_kv_normed, d_positions, l2_dense.swa_kv_cache, &step_meta, l2_cr)?;
    attn.compress_kv_step_v4(
        stream,
        &V4CompressorStepParams {
            kv_latent: d_comp_latent_f32,
            gate_logits: d_comp_gate_f32,
            ape: l2_comp_ape,
            positions: d_positions,
            token_to_req: d_token_to_req,
            state_slot_mapping: d_swa_slots,
            kv_slot_mapping: d_cmp_slots,
            state_ring: l2_state_ring,
            rms_norm_weight: l2_comp_norm,
            out_pre_rope_latent: d_comp_pre_rope_bf16,
            compressed_kv_cache: l2_cmp_kv_cache,
            num_tokens: rows,
            compress_ratio: l2_cr,
            head_dim: model_cfg.head_dim,
            coff: l2_coff,
            ring_capacity: state_ring_cap,
            input_is_bf16: false,
            weight_is_bf16: true,
            page_tokens: l2_page_tokens,
            page_stride_bytes: l2_kv_page_bytes,
        },
    )?;

    dumper.bf16_device(
        stream,
        "l2_comp_kv_latent",
        &[rows, model_cfg.head_dim],
        d_comp_pre_rope_bf16,
    )?;

    exl3.bf16_row_gemv(
        stream,
        d_layer_in,
        l2_idx_comp_wkv,
        d_idx_comp_latent_f32,
        rows,
        h,
        2 * model_cfg.index_head_dim,
        true,
    )?;
    exl3.bf16_row_gemv(
        stream,
        d_layer_in,
        l2_idx_comp_wgate,
        d_idx_comp_gate_f32,
        rows,
        h,
        2 * model_cfg.index_head_dim,
        true,
    )?;
    attn.compress_kv_step_v4(
        stream,
        &V4CompressorStepParams {
            kv_latent: d_idx_comp_latent_f32,
            gate_logits: d_idx_comp_gate_f32,
            ape: l2_idx_comp_ape,
            positions: d_positions,
            token_to_req: d_token_to_req,
            state_slot_mapping: d_swa_slots,
            kv_slot_mapping: d_cmp_slots,
            state_ring: l2_idx_state_ring,
            rms_norm_weight: l2_idx_comp_norm,
            out_pre_rope_latent: d_idx_comp_pre_rope_bf16,
            compressed_kv_cache: l2_idx_k_cache,
            num_tokens: rows,
            compress_ratio: l2_cr,
            head_dim: model_cfg.index_head_dim,
            coff: 2,
            ring_capacity: state_ring_cap,
            input_is_bf16: false,
            weight_is_bf16: true,
            page_tokens: l2_page_tokens,
            page_stride_bytes: l2_idx_page_bytes,
        },
    )?;

    run_dense_linear(&exl3, stream, &l2_idx_wq_b, d_qr_normed, d_idx_q_bf16, rows)?;
    attn.indexer_q_rope_quant(
        stream,
        d_idx_q_bf16,
        d_idx_weights_bf16,
        d_positions,
        d_idx_q_fp8,
        d_idx_weights_f32,
        rows,
        l2_cr,
        true,
    )?;
    attn.sparse_indexer_topk_full(
        stream,
        &IndexerStepParams {
            index_q_fp8: d_idx_q_fp8,
            index_weights: d_idx_weights_f32,
            index_k_cache: l2_idx_k_cache,
            out_topk_indices: d_topk_indices,
            candidate_blocks: DevicePtr::NULL,
            cu_seqlens_q: d_cu_seqlens_q,
            seq_lens: d_seq_lens,
            block_tables: d_cmp_bt,
            slot_mapping: d_swa_slots,
            num_tokens: rows,
            num_reqs: 1,
            is_causal: true,
            compress_ratio: l2_cr,
            max_seq_len: rows,
            is_candidate_source: false,
            topk: model_cfg.index_topk,
            block_table_stride: max_blocks,
            k_page_tokens: l2_page_tokens,
            k_page_stride_bytes: l2_idx_page_bytes,
        },
    )?;
    let l2_idx_topk = read_i32(stream, d_topk_indices, rows * model_cfg.index_topk)?;
    dumper.i32("l2_idx_topk", &[rows, model_cfg.index_topk], &l2_idx_topk)?;
    let last_topk_valid: Vec<i32> = l2_idx_topk[(rows - 1) * model_cfg.index_topk..rows * model_cfg.index_topk]
        .iter()
        .copied()
        .filter(|&x| x >= 0)
        .collect();

    attn.sparse_mla_forward(
        stream,
        &SparseMlaParams {
            q: d_q,
            swa_kv_cache: l2_dense.swa_kv_cache,
            swa_indices: attn.swa_indices_ptr(),
            swa_lens: attn.swa_lens_ptr(),
            swa_stride: attn_wcfg.swa_width(),
            swa_page_tokens: attn_wcfg.page_tokens,
            swa_page_stride_bytes: attn_wcfg.kv_page_stride_bytes,
            cmp_kv_cache: l2_cmp_kv_cache,
            cmp_indices: d_topk_indices,
            cmp_block_table: d_cmp_bt,
            token_to_req: attn.token_to_req_ptr(),
            cmp_stride: model_cfg.index_topk,
            cmp_bt_stride: attn_wcfg.block_table_stride,
            cmp_page_tokens: l2_page_tokens,
            cmp_page_stride_bytes: l2_kv_page_bytes,
            cmp_indices_are_global: false,
            attn_sink: l2_dense.attn_sink,
            out_o: d_o,
            num_tokens: rows,
            local_heads,
            num_splits,
            bmm1_scale,
        },
    )?;
    run_wo_proj(
        &exl3,
        &attn,
        comm.as_ref(),
        stream,
        &l2_dense,
        d_o,
        d_positions,
        d_o_rot,
        d_wo_a_out,
        d_sublayer_out,
        rows,
        h,
        local_o_groups,
        heads_per_group,
        l2_cr,
        args.tp_size,
    )?;
    dumper.bf16_device(stream, "l2_o_proj", &[rows, h], d_sublayer_out)?;

    if is_rank0 {
        let manifest = json!({
            "prompt": args.prompt,
            "enable_thinking": false,
            "tp_size": args.tp_size,
            "tp_rank": args.tp_rank,
            "num_tokens": rows,
            "token_ids": token_ids_u32,
            "l0_mhc_attn_mixes": {
                "pre": tensors.get("l0_mhc_attn_pre"),
                "post": tensors.get("l0_mhc_attn_post"),
                "comb": tensors.get("l0_mhc_attn_comb"),
            },
            "l0_router_topk": router_summary(rows, topk_experts, &l0_r_ids, &l0_r_wts),
            "l1_router_topk": router_summary(rows, topk_experts, &l1_r_ids, &l1_r_wts),
            "l2_idx_topk_last_token_valid": last_topk_valid,
            "lm_head_top10_last_token": lm_head_top10_last,
            "tensors": Value::Object(tensors),
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| EngineError::Config {
            field: "manifest".to_owned(),
            reason: e.to_string(),
        })?;
        write_bin(&args.out_dir, "manifest.json", &manifest_bytes)?;
        println!(
            "wrote dsv4 parity dump ({rows} tokens) to {}",
            args.out_dir.display()
        );
    }

    Ok(())
}
