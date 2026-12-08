// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Real-weight CUDA-graph-timed per-kernel microbenchmark for DeepSeek-V4-Flash (`dsv4-exl3`).
//!
//! Loads real TP-sharded checkpoint weights via `dsv4-loader` (`L00` & `L01` routed EXL3-K2 `mcg`
//! MoE banks, `L00` WFMT FP8-128 / FP6 `e2m3rel32` dense projections & shared expert, `lm_head`,
//! `L00`/`L01` BF16 routers, `L00` mHC weights, `L02` BF16 compressor/indexer + MXFP8
//! `indexer.wq_b`, and `mtp.0` MXFP8 `main_proj` + `wo_a`), flushes L2 between timed CUDA-graph
//! replays, and prints per-kernel latencies + effective DRAM GB/s.
//!
//! Usage:
//!   dsv4_layer_bench --model-dir <path> [--wfmt <path>] [--tp-size 2] [--tp-rank 0]
//!                    [--device 0] [--rows 1,6,12,24] [--prefill 512]
//!                    [--warmup 20] [--iters 60] [--no-l2-flush]

use half::bf16;
use std::collections::BTreeSet;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use dsv4_core::{Codebook, DevicePtr, Result};
use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer};
use dsv4_exl3::{CudaExl3Kernels, Exl3Kernels, MoeBankView};
use dsv4_loader::{
    CheckpointIndex, FileWeightLoader, Fp8Block128Weight, HostTensor, Mxfp8ShardMode, Mxfp8Weight,
    RoutedMoeBank, WeightLoader, WfmtE2m3Weight, WfmtOverlay,
};

struct CliArgs {
    model_dir: PathBuf,
    wfmt_path: Option<PathBuf>,
    tp_size: usize,
    tp_rank: usize,
    device: i32,
    rows: Vec<usize>,
    prefill: Option<usize>,
    warmup: usize,
    iters: usize,
    flush_l2: bool,
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let mut model_dir: Option<PathBuf> = env::var_os("DSV4_MODEL_DIR").map(PathBuf::from);
    let mut wfmt_path: Option<PathBuf> = env::var_os("DSV4_WFMT").map(PathBuf::from);
    let mut tp_size = 2usize;
    let mut tp_rank = 0usize;
    let mut device = 0i32;
    let mut rows = vec![1usize, 6, 12, 24];
    let mut prefill: Option<usize> = None;
    let mut warmup: Option<usize> = None;
    let mut iters: Option<usize> = None;
    let mut flush_l2 = true;

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model-dir" => {
                let v = it.next().ok_or("--model-dir requires a value")?;
                model_dir = Some(PathBuf::from(v));
            }
            "--wfmt" => {
                let v = it.next().ok_or("--wfmt requires a value")?;
                wfmt_path = Some(PathBuf::from(v));
            }
            "--tp-size" => {
                let v = it.next().ok_or("--tp-size requires a value")?;
                tp_size = v.parse().map_err(|_| format!("invalid --tp-size: {v}"))?;
            }
            "--tp-rank" => {
                let v = it.next().ok_or("--tp-rank requires a value")?;
                tp_rank = v.parse().map_err(|_| format!("invalid --tp-rank: {v}"))?;
            }
            "--device" => {
                let v = it.next().ok_or("--device requires a value")?;
                device = v.parse().map_err(|_| format!("invalid --device: {v}"))?;
            }
            "--rows" => {
                let v = it.next().ok_or("--rows requires a comma-separated list")?;
                rows = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| format!("invalid row count: {s}")))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if rows.is_empty() {
                    return Err("--rows must not be empty".to_owned());
                }
            }
            "--prefill" => {
                let v = it.next().ok_or("--prefill requires a chunk row count")?;
                let n: usize = v.parse().map_err(|_| format!("invalid --prefill: {v}"))?;
                if n == 0 {
                    return Err("--prefill must be >= 1".to_owned());
                }
                prefill = Some(n);
            }
            "--warmup" => {
                let v = it.next().ok_or("--warmup requires a value")?;
                warmup = Some(v.parse().map_err(|_| format!("invalid --warmup: {v}"))?);
            }
            "--iters" => {
                let v = it.next().ok_or("--iters requires a value")?;
                iters = Some(v.parse().map_err(|_| format!("invalid --iters: {v}"))?);
            }
            "--no-l2-flush" => {
                flush_l2 = false;
            }
            "-h" | "--help" => {
                return Err(concat!(
                    "Usage: dsv4_layer_bench --model-dir <path> [--wfmt <path>] [--tp-size 2] [--tp-rank 0]\n",
                    "                        [--device 0] [--rows 1,6,12,24] [--prefill 512]\n",
                    "                        [--warmup 20] [--iters 60] [--no-l2-flush]"
                )
                .to_owned());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let model_dir = model_dir.ok_or(
        "missing --model-dir <path> (or DSV4_MODEL_DIR env var); run with --help for usage",
    )?;
    if wfmt_path.is_none() {
        for cand in [
            model_dir.join("fp6/wfmt.json"),
            model_dir.join("wfmt.json"),
        ] {
            if cand.is_file() {
                wfmt_path = Some(cand);
                break;
            }
        }
    }
    let warmup = warmup.unwrap_or(if prefill.is_some() { 3 } else { 20 });
    let iters = iters.unwrap_or(if prefill.is_some() { 10 } else { 60 });
    if iters == 0 {
        return Err("--iters must be >= 1".to_owned());
    }
    Ok(CliArgs {
        model_dir,
        wfmt_path,
        tp_size,
        tp_rank,
        device,
        rows,
        prefill,
        warmup,
        iters,
        flush_l2,
    })
}

enum DevWfmtDense {
    Fp8 {
        wgemm: DeviceBuffer,
        raw: DeviceBuffer,
        marlin_scales: DeviceBuffer,
        raw_e8m0: DeviceBuffer,
        n: usize,
        k: usize,
        weight_bytes: usize,
    },
    E2m3 {
        codes: DeviceBuffer,
        shifts: DeviceBuffer,
        marlin_scales: DeviceBuffer,
        raw_e8m0: DeviceBuffer,
        n: usize,
        k: usize,
        weight_bytes: usize,
    },
}

impl DevWfmtDense {
    fn upload_fp8(w: &Fp8Block128Weight) -> Result<Self> {
        let n = w.weight.shape[0];
        let k = w.weight.shape[1];
        let wgemm = DeviceBuffer::from_bytes(&w.wgemm_fp8)?;
        let raw = DeviceBuffer::from_bytes(&w.weight.data)?;
        let marlin_scales = DeviceBuffer::from_slice(&w.marlin_scales_bf16)?;
        let raw_e8m0 = DeviceBuffer::from_bytes(&w.scale.data)?;
        let weight_bytes = wgemm.len() + raw_e8m0.len();
        Ok(Self::Fp8 {
            wgemm,
            raw,
            marlin_scales,
            raw_e8m0,
            n,
            k,
            weight_bytes,
        })
    }

    fn upload_e2m3(w: &WfmtE2m3Weight) -> Result<Self> {
        let codes = DeviceBuffer::from_bytes(&w.wgemm_codes)?;
        let shifts = DeviceBuffer::from_bytes(&w.wgemm_shifts)?;
        let marlin_scales = DeviceBuffer::from_slice(&w.marlin_scales_bf16)?;
        let raw_e8m0 = DeviceBuffer::from_bytes(&w.scale_e8m0.data)?;
        let weight_bytes = codes.len() + shifts.len() + raw_e8m0.len();
        Ok(Self::E2m3 {
            codes,
            shifts,
            marlin_scales,
            raw_e8m0,
            n: w.out_features,
            k: w.in_features,
            weight_bytes,
        })
    }

    fn load(
        loader: &FileWeightLoader,
        index: &CheckpointIndex,
        overlay: Option<&WfmtOverlay>,
        prefix: &str,
        shard_mode: Mxfp8ShardMode,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        if let Some(ov) = overlay {
            if ov.has_e2m3(&w_key) {
                let w = loader.load_wfmt_e2m3(index, ov, prefix, shard_mode)?;
                return Self::upload_e2m3(&w);
            }
        }
        let w = loader.load_fp8_block128(index, prefix, shard_mode)?;
        Self::upload_fp8(&w)
    }

    fn out_dim(&self) -> usize {
        match self {
            Self::Fp8 { n, .. } | Self::E2m3 { n, .. } => *n,
        }
    }

    fn in_dim(&self) -> usize {
        match self {
            Self::Fp8 { k, .. } | Self::E2m3 { k, .. } => *k,
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Self::Fp8 { weight_bytes, .. } | Self::E2m3 { weight_bytes, .. } => *weight_bytes,
        }
    }

    fn launch_dense(
        &self,
        kernels: &CudaExl3Kernels,
        stream: CudaStream,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        match self {
            Self::Fp8 {
                wgemm,
                raw,
                marlin_scales,
                raw_e8m0,
                n,
                k,
                ..
            } => {
                let w_ptr = if rows <= 48 { wgemm.as_ptr() } else { raw.as_ptr() };
                kernels.wfmt_dense_linear(
                    stream,
                    0,
                    w_ptr,
                    DevicePtr::NULL,
                    marlin_scales.as_ptr(),
                    raw_e8m0.as_ptr(),
                    x_bf16,
                    y_bf16,
                    rows,
                    *n,
                    *k,
                    DevicePtr::NULL,
                )
            }
            Self::E2m3 {
                codes,
                shifts,
                marlin_scales,
                raw_e8m0,
                n,
                k,
                ..
            } => kernels.wfmt_dense_linear(
                stream,
                1,
                codes.as_ptr(),
                shifts.as_ptr(),
                marlin_scales.as_ptr(),
                raw_e8m0.as_ptr(),
                x_bf16,
                y_bf16,
                rows,
                *n,
                *k,
                DevicePtr::NULL,
            ),
        }
    }

    fn launch_batched(
        &self,
        kernels: &CudaExl3Kernels,
        stream: CudaStream,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        rows: usize,
        groups: usize,
    ) -> Result<()> {
        let n_per_group = self.out_dim() / groups;
        match self {
            Self::Fp8 {
                wgemm,
                raw,
                marlin_scales,
                raw_e8m0,
                k,
                ..
            } => kernels.fp8_block128_batched_linear(
                stream,
                wgemm.as_ptr(),
                raw.as_ptr(),
                marlin_scales.as_ptr(),
                raw_e8m0.as_ptr(),
                x_bf16,
                y_bf16,
                rows,
                groups,
                n_per_group,
                *k,
                DevicePtr::NULL,
            ),
            Self::E2m3 {
                codes,
                shifts,
                marlin_scales,
                raw_e8m0,
                k,
                ..
            } => kernels.wfmt_batched_linear_fmt(
                stream,
                1,
                codes.as_ptr(),
                shifts.as_ptr(),
                marlin_scales.as_ptr(),
                raw_e8m0.as_ptr(),
                x_bf16,
                y_bf16,
                rows,
                groups,
                n_per_group,
                *k,
                DevicePtr::NULL,
            ),
        }
    }
}

struct DevMoeBank {
    _w13_trellis: DeviceBuffer,
    _w2_trellis: DeviceBuffer,
    _off1: DeviceBuffer,
    _off3: DeviceBuffer,
    _off2: DeviceBuffer,
    _k_gu: DeviceBuffer,
    _k_d: DeviceBuffer,
    _gu_suh: DeviceBuffer,
    _gu_svh: DeviceBuffer,
    _d_suh: DeviceBuffer,
    _d_svh: DeviceBuffer,
    _perm: DeviceBuffer,
    view: MoeBankView,
    k_gu_host: Vec<i32>,
    k_d_host: Vec<i32>,
    perm_host: Vec<usize>,
}

impl DevMoeBank {
    fn upload(b: &RoutedMoeBank) -> Result<Self> {
        let w13_trellis = DeviceBuffer::from_slice(&b.w13_trellis)?;
        let w2_trellis = DeviceBuffer::from_slice(&b.w2_trellis)?;
        let off1 = DeviceBuffer::from_slice(&b.off_w1_bytes)?;
        let off3 = DeviceBuffer::from_slice(&b.off_w3_bytes)?;
        let off2 = DeviceBuffer::from_slice(&b.off_w2_bytes)?;
        let k_gu = DeviceBuffer::from_slice(&b.k_gu)?;
        let k_d = DeviceBuffer::from_slice(&b.k_d)?;
        let gu_suh = DeviceBuffer::from_slice(&b.w13_suh)?;
        let gu_svh = DeviceBuffer::from_slice(&b.w13_svh)?;
        let d_suh = DeviceBuffer::from_slice(&b.w2_suh)?;
        let d_svh = DeviceBuffer::from_slice(&b.w2_svh)?;
        let perm_i64: Vec<i64> = b.perm.iter().map(|&p| p as i64).collect();
        let perm = DeviceBuffer::from_slice(&perm_i64)?;

        let view = MoeBankView {
            w13_trellis: w13_trellis.as_ptr(),
            w2_trellis: w2_trellis.as_ptr(),
            off1: off1.as_ptr(),
            off3: off3.as_ptr(),
            off2: off2.as_ptr(),
            k_gu: k_gu.as_ptr(),
            k_d: k_d.as_ptr(),
            gu_suh: gu_suh.as_ptr(),
            gu_svh: gu_svh.as_ptr(),
            d_suh: d_suh.as_ptr(),
            d_svh: d_svh.as_ptr(),
            perm: perm.as_ptr(),
            num_experts: b.num_experts,
            hidden: b.hidden,
            inter_local: b.inter_local,
            has_shared_slot: b.has_shared_slot,
        };

        Ok(Self {
            _w13_trellis: w13_trellis,
            _w2_trellis: w2_trellis,
            _off1: off1,
            _off3: off3,
            _off2: off2,
            _k_gu: k_gu,
            _k_d: k_d,
            _gu_suh: gu_suh,
            _gu_svh: gu_svh,
            _d_suh: d_suh,
            _d_svh: d_svh,
            _perm: perm,
            view,
            k_gu_host: b.k_gu.clone(),
            k_d_host: b.k_d.clone(),
            perm_host: b.perm.clone(),
        })
    }

    fn active_weight_bytes(&self, logical_ids: &[i32]) -> (usize, usize) {
        let mut phys_set = BTreeSet::new();
        for &id in logical_ids {
            phys_set.insert(self.perm_host[id as usize]);
        }
        let unique_routed = phys_set.len();
        let h = self.view.hidden;
        let i = self.view.inter_local;
        let mut bytes = 0usize;
        for &p in &phys_set {
            let kgu = self.k_gu_host[p] as usize;
            let kd = self.k_d_host[p] as usize;
            bytes += 2 * (h * i * kgu / 8 + (h + i) * 2);
            bytes += i * h * kd / 8 + (i + h) * 2;
        }
        (unique_routed, bytes)
    }
}

struct DevMxfp8 {
    weight: DeviceBuffer,
    scale: DeviceBuffer,
    out_dim: usize,
    in_dim: usize,
    weight_bytes: usize,
}

impl DevMxfp8 {
    fn upload(m: &Mxfp8Weight) -> Result<Self> {
        let weight = DeviceBuffer::from_bytes(&m.weight.data)?;
        let scale = DeviceBuffer::from_bytes(&m.scale.data)?;
        let weight_bytes = weight.len() + scale.len();
        Ok(Self {
            weight,
            scale,
            out_dim: m.weight.shape[0],
            in_dim: m.weight.shape[1],
            weight_bytes,
        })
    }
}

struct DevRouter {
    weight: DeviceBuffer,
    bias: DeviceBuffer,
    bias_vl: DeviceBuffer,
    num_experts: usize,
    hidden: usize,
    weight_bytes: usize,
}

impl DevRouter {
    fn load(loader: &FileWeightLoader, index: &CheckpointIndex, layer: usize) -> Result<Self> {
        let w = loader.load_tensor(index, &format!("layers.{layer}.ffn.gate.weight"))?;
        let b = loader.load_tensor(index, &format!("layers.{layer}.ffn.gate.bias"))?;
        let b_vl = loader.load_tensor(index, &format!("layers.{layer}.ffn.gate.bias_vl"))?;
        let num_experts = w.shape[0];
        let hidden = w.shape[1];
        let weight = DeviceBuffer::from_bytes(&w.data)?;
        let bias = DeviceBuffer::from_bytes(&b.data)?;
        let bias_vl = DeviceBuffer::from_bytes(&b_vl.data)?;
        let weight_bytes = weight.len() + bias.len();
        Ok(Self {
            weight,
            bias,
            bias_vl,
            num_experts,
            hidden,
            weight_bytes,
        })
    }
}

struct DevMhc {
    hc_fn: DeviceBuffer,
    hc_scale: DeviceBuffer,
    hc_base: DeviceBuffer,
    norm_w: DeviceBuffer,
    mix_bytes: usize,
    norm_bytes: usize,
}

impl DevMhc {
    fn load(loader: &FileWeightLoader, index: &CheckpointIndex, layer: usize) -> Result<Self> {
        let hc_fn_t = loader.load_tensor(index, &format!("layers.{layer}.hc_ffn_fn"))?;
        let hc_scale_t = loader.load_tensor(index, &format!("layers.{layer}.hc_ffn_scale"))?;
        let hc_base_t = loader.load_tensor(index, &format!("layers.{layer}.hc_ffn_base"))?;
        let norm_w_t = loader.load_tensor(index, &format!("layers.{layer}.ffn_norm.weight"))?;
        let hc_fn = DeviceBuffer::from_bytes(&hc_fn_t.data)?;
        let hc_scale = DeviceBuffer::from_bytes(&hc_scale_t.data)?;
        let hc_base = DeviceBuffer::from_bytes(&hc_base_t.data)?;
        let norm_w = DeviceBuffer::from_bytes(&norm_w_t.data)?;
        let mix_bytes = hc_fn.len() + hc_scale.len() + hc_base.len();
        let norm_bytes = norm_w.len();
        Ok(Self {
            hc_fn,
            hc_scale,
            hc_base,
            norm_w,
            mix_bytes,
            norm_bytes,
        })
    }
}

struct DevBf16Linear {
    weight: DeviceBuffer,
    out_dim: usize,
    in_dim: usize,
    weight_bytes: usize,
}

impl DevBf16Linear {
    fn upload(t: &HostTensor) -> Result<Self> {
        let weight = DeviceBuffer::from_bytes(&t.data)?;
        let weight_bytes = weight.len();
        Ok(Self {
            weight,
            out_dim: t.shape[0],
            in_dim: t.shape[1],
            weight_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TimingStats {
    p50_us: f64,
    mean_us: f64,
    p90_us: f64,
    bytes: usize,
}

impl TimingStats {
    fn bw_gbs(self) -> f64 {
        if self.p50_us > 0.0 && self.bytes > 0 {
            (self.bytes as f64) / (self.p50_us * 1000.0)
        } else {
            0.0
        }
    }
}

struct L2Flusher {
    enabled: bool,
    buf_a: DeviceBuffer,
    buf_b: DeviceBuffer,
    out_idx: DeviceBuffer,
    out_max: DeviceBuffer,
    out_lse: DeviceBuffer,
    rows: usize,
    cols: usize,
}

impl L2Flusher {
    fn new(enabled: bool) -> Result<Self> {
        let rows = if enabled { 1024 } else { 0 };
        let cols = if enabled { 32768 } else { 0 };
        let buf_a = DeviceBuffer::alloc_zeroed(rows * cols * 2)?;
        let buf_b = DeviceBuffer::alloc_zeroed(rows * cols * 2)?;
        let out_idx = DeviceBuffer::alloc_zeroed(rows.max(1) * 4)?;
        let out_max = DeviceBuffer::alloc_zeroed(rows.max(1) * 4)?;
        let out_lse = DeviceBuffer::alloc_zeroed(rows.max(1) * 4)?;
        Ok(Self {
            enabled,
            buf_a,
            buf_b,
            out_idx,
            out_max,
            out_lse,
            rows,
            cols,
        })
    }

    fn flush(&self, kernels: &CudaExl3Kernels, stream: CudaStream) -> Result<()> {
        if self.enabled && self.rows > 0 {
            kernels.bf16_add_row_reduce_lse(
                stream,
                self.buf_a.as_ptr(),
                self.buf_b.as_ptr(),
                self.out_idx.as_ptr(),
                self.out_max.as_ptr(),
                self.out_lse.as_ptr(),
                self.rows,
                self.cols,
                0,
            )?;
        }
        Ok(())
    }
}

fn bench_graph<F>(
    stream: CudaStream,
    kernels: &CudaExl3Kernels,
    flusher: &L2Flusher,
    warmup: usize,
    iters: usize,
    bytes: usize,
    mut launch: F,
) -> Result<TimingStats>
where
    F: FnMut(CudaStream) -> Result<()>,
{
    launch(stream)?;
    stream.sync()?;

    stream.begin_capture()?;
    let cap_res = launch(stream);
    let exec = match cap_res {
        Ok(()) => stream.end_capture_instantiate()?,
        Err(e) => {
            let _ = stream.end_capture_instantiate();
            return Err(e);
        }
    };

    for _ in 0..warmup {
        flusher.flush(kernels, stream)?;
        exec.launch(stream)?;
    }
    stream.sync()?;

    let mut starts = Vec::with_capacity(iters);
    let mut ends = Vec::with_capacity(iters);
    for _ in 0..iters {
        starts.push(CudaEvent::create_with_timing()?);
        ends.push(CudaEvent::create_with_timing()?);
    }

    for i in 0..iters {
        flusher.flush(kernels, stream)?;
        starts[i].record(stream)?;
        exec.launch(stream)?;
        ends[i].record(stream)?;
    }
    stream.sync()?;

    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        let ms = starts[i].elapsed_ms(ends[i])?;
        samples.push(f64::from(ms) * 1000.0);
        starts[i].destroy()?;
        ends[i].destroy()?;
    }
    exec.destroy()?;

    samples.sort_by(|a, b| a.total_cmp(b));
    let mean_us = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50_us = samples[samples.len() / 2];
    let p90_us = samples[((samples.len() - 1) * 9) / 10];

    Ok(TimingStats {
        p50_us,
        mean_us,
        p90_us,
        bytes,
    })
}

fn fill_unit_rms_bf16(len: usize, seed: u64) -> Vec<u16> {
    let mut s = seed.max(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = (s as f64) / (u64::MAX as f64);
        let v = ((u * 2.0 - 1.0) * 1.732_050_8) as f32;
        out.push(bf16::from_f32(v).to_bits());
    }
    out
}

fn print_stat(name: &str, s: TimingStats) {
    println!(
        "  {name:<36} | p50={:8.1} us | mean={:8.1} us | p90={:8.1} us | {:6.1} GB/s",
        s.p50_us,
        s.mean_us,
        s.p90_us,
        s.bw_gbs()
    );
}

fn run(args: CliArgs) -> Result<()> {
    let t_start = Instant::now();
    dsv4_cuda::set_device(args.device)?;
    let sms = dsv4_cuda::sm_count(args.device)?;
    let (mem_free, mem_total) = dsv4_cuda::mem_info()?;

    println!("==========================================================================================");
    println!("dsv4-exl3 Real-Weight CUDA-Graph Kernel Microbenchmark (DeepSeek-V4-Flash)");
    println!("==========================================================================================");
    println!(
        "Device: {} ({} SMs, free/total GPU mem: {:.1}/{:.1} GiB) | TP{}-rank{} | rows={:?} | warmup={} iters={} | L2-flush={}",
        args.device,
        sms,
        mem_free as f64 / 1_073_741_824.0,
        mem_total as f64 / 1_073_741_824.0,
        args.tp_size,
        args.tp_rank,
        args.rows,
        args.warmup,
        args.iters,
        if args.flush_l2 { "ON" } else { "OFF" }
    );

    let loader = FileWeightLoader::new(args.tp_size, args.tp_rank)?;
    let cfg = loader.load_config(&args.model_dir)?;
    let plan = loader.load_exl3_plan(&args.model_dir, &cfg)?;
    let index = CheckpointIndex::open(&args.model_dir)?;
    let overlay = match &args.wfmt_path {
        Some(p) => Some(WfmtOverlay::open(p)?),
        None => None,
    };

    let hidden = cfg.hidden_size;
    let local_o_groups = cfg.local_o_groups(args.tp_size)?;
    let heads_per_group = cfg.num_attention_heads / cfg.o_groups;
    let wo_a_in_local = local_o_groups * heads_per_group * cfg.head_dim;
    let inter_local = cfg.moe_intermediate_size / args.tp_size;

    let t_load = Instant::now();
    let bank_l0_host =
        loader.load_routed_moe_bank(&index, &plan, 0, "layers.0.ffn.experts", None)?;
    let bank_l0 = DevMoeBank::upload(&bank_l0_host)?;
    drop(bank_l0_host);

    let wq_a = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.attn.wq_a",
        Mxfp8ShardMode::Replicated,
    )?;
    let wkv = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.attn.wkv",
        Mxfp8ShardMode::Replicated,
    )?;
    let wq_b = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.attn.wq_b",
        Mxfp8ShardMode::ColumnParallel,
    )?;
    let wo_a = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.attn.wo_a",
        Mxfp8ShardMode::ColumnParallel,
    )?;
    let wo_b = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.attn.wo_b",
        Mxfp8ShardMode::RowParallel,
    )?;
    let sh_w1 = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.ffn.shared_experts.w1",
        Mxfp8ShardMode::ColumnParallel,
    )?;
    let sh_w2 = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "layers.0.ffn.shared_experts.w2",
        Mxfp8ShardMode::RowParallel,
    )?;
    let lm_head = DevWfmtDense::load(
        &loader,
        &index,
        overlay.as_ref(),
        "lm_head",
        Mxfp8ShardMode::ColumnParallel,
    )?;

    let router_l0 = DevRouter::load(&loader, &index, 0)?;
    let mhc_l0 = DevMhc::load(&loader, &index, 0)?;
    let comp_wkv =
        DevBf16Linear::upload(&loader.load_tensor(&index, "layers.2.attn.compressor.wkv.weight")?)?;
    let idx_wq_b = DevMxfp8::upload(&loader.load_mxfp8(
        &index,
        "layers.2.attn.indexer.wq_b",
        Mxfp8ShardMode::Replicated,
    )?)?;

    println!("Loaded real weights in {:.2}s", t_load.elapsed().as_secs_f64());

    let kernels = CudaExl3Kernels::for_dsv4_flash(args.device, args.tp_size)?;
    let stream = CudaStream::create()?;
    let flusher = L2Flusher::new(args.flush_l2)?;

    let max_rows = args
        .prefill
        .unwrap_or_else(|| *args.rows.iter().max().unwrap_or(&1));
    let hc = cfg.hc_mult;
    let topk = cfg.num_experts_per_tok;
    let swiglu_limit = cfg.swiglu_limit;
    let rms_eps = cfg.rms_norm_eps as f32;
    let hc_eps = cfg.hc_eps as f32;
    let hc_post_alpha = cfg.hc_post_alpha;
    let sinkhorn_iters = cfg.hc_sinkhorn_iters;
    let routed_scale = cfg.routed_scaling_factor;

    let x_h = DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * hidden, 0x51a7_0001))?;
    let x_q = DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * wq_b.in_dim(), 0x51a7_0002))?;
    let x_woa =
        DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * wo_a_in_local, 0x51a7_0003))?;
    let x_wob =
        DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * wo_b.in_dim(), 0x51a7_0004))?;
    let residual_in =
        DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * hc * hidden, 0x51a7_0007))?;
    let residual_out = DeviceBuffer::alloc(max_rows * hc * hidden * 2)?;
    let layer_input = DeviceBuffer::alloc(max_rows * hidden * 2)?;
    let mhc_pre = DeviceBuffer::alloc(max_rows * hc * 4)?;
    let mhc_post = DeviceBuffer::alloc(max_rows * hc * 4)?;
    let mhc_comb = DeviceBuffer::alloc(max_rows * hc * hc * 4)?;
    let token_ids = DeviceBuffer::from_slice(&vec![1000i64; max_rows])?;

    let out_h = DeviceBuffer::alloc(max_rows * hidden * 2)?;
    let out_wqa = DeviceBuffer::alloc(max_rows * wq_a.out_dim() * 2)?;
    let out_wkv = DeviceBuffer::alloc(max_rows * wkv.out_dim() * 2)?;
    let out_wqb = DeviceBuffer::alloc(max_rows * wq_b.out_dim() * 2)?;
    let out_woa = DeviceBuffer::alloc(max_rows * wo_a.out_dim() * 2)?;
    let out_sh_w1 = DeviceBuffer::alloc(max_rows * sh_w1.out_dim() * 2)?;
    let x_sh_d = DeviceBuffer::from_slice(&fill_unit_rms_bf16(max_rows * inter_local, 0x51a7_0008))?;
    let out_lm_head = DeviceBuffer::alloc(max_rows * lm_head.out_dim() * 2)?;
    let out_idx_wqb = DeviceBuffer::alloc(max_rows * idx_wq_b.out_dim * 2)?;
    let out_comp = DeviceBuffer::alloc(max_rows * comp_wkv.out_dim * 2)?;
    let l0_ids = DeviceBuffer::alloc(max_rows * topk * 4)?;
    let l0_wts = DeviceBuffer::alloc(max_rows * topk * 4)?;

    kernels.mhc_compute_mixes(
        stream,
        residual_in.as_ptr(),
        mhc_l0.hc_fn.as_ptr(),
        mhc_l0.hc_scale.as_ptr(),
        mhc_l0.hc_base.as_ptr(),
        mhc_pre.as_ptr(),
        mhc_post.as_ptr(),
        mhc_comb.as_ptr(),
        max_rows,
        hidden,
        hc,
        rms_eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    )?;
    stream.sync()?;

    let row_list = if let Some(p) = args.prefill {
        vec![p]
    } else {
        args.rows.clone()
    };

    for r in row_list {
        kernels.router_topk(
            stream,
            x_h.as_ptr(),
            router_l0.weight.as_ptr(),
            router_l0.bias.as_ptr(),
            router_l0.bias_vl.as_ptr(),
            token_ids.as_ptr(),
            l0_ids.as_ptr(),
            l0_wts.as_ptr(),
            r,
            router_l0.num_experts,
            router_l0.hidden,
            topk,
            routed_scale,
        )?;
        stream.sync()?;
        let ids_host: Vec<i32> = l0_ids.copy_to_vec(r * topk)?;
        let (uniq, moe_bytes) = bank_l0.active_weight_bytes(&ids_host);

        println!("\n--- rows = {r} (L00 active routed experts = {uniq}) ---");
        print_stat(
            "moe_v4 (mcg)",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, moe_bytes, |s| {
                kernels.moe_prep_and_grouped_pipe_v4(
                    s,
                    x_h.as_ptr(),
                    l0_ids.as_ptr(),
                    l0_wts.as_ptr(),
                    DevicePtr::NULL,
                    &bank_l0.view,
                    out_h.as_ptr(),
                    DevicePtr::NULL,
                    r,
                    topk,
                    swiglu_limit,
                    false,
                    1,
                    Codebook::Mcg,
                )
            })?,
        );
        print_stat(
            "wfmt wq_a",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, wq_a.weight_bytes(), |s| {
                wq_a.launch_dense(&kernels, s, x_h.as_ptr(), out_wqa.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt wkv",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, wkv.weight_bytes(), |s| {
                wkv.launch_dense(&kernels, s, x_h.as_ptr(), out_wkv.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt wq_b",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, wq_b.weight_bytes(), |s| {
                wq_b.launch_dense(&kernels, s, x_q.as_ptr(), out_wqb.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt wo_a (batched)",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, wo_a.weight_bytes(), |s| {
                wo_a.launch_batched(&kernels, s, x_woa.as_ptr(), out_woa.as_ptr(), r, local_o_groups)
            })?,
        );
        print_stat(
            "wfmt wo_b",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, wo_b.weight_bytes(), |s| {
                wo_b.launch_dense(&kernels, s, x_wob.as_ptr(), out_h.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt shared.w1",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, sh_w1.weight_bytes(), |s| {
                sh_w1.launch_dense(&kernels, s, x_h.as_ptr(), out_sh_w1.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt shared.w2",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, sh_w2.weight_bytes(), |s| {
                sh_w2.launch_dense(&kernels, s, x_sh_d.as_ptr(), out_h.as_ptr(), r)
            })?,
        );
        print_stat(
            "wfmt lm_head",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, lm_head.weight_bytes(), |s| {
                lm_head.launch_dense(&kernels, s, x_h.as_ptr(), out_lm_head.as_ptr(), r)
            })?,
        );
        print_stat(
            "router_topk",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, router_l0.weight_bytes, |s| {
                kernels.router_topk(
                    s,
                    x_h.as_ptr(),
                    router_l0.weight.as_ptr(),
                    router_l0.bias.as_ptr(),
                    router_l0.bias_vl.as_ptr(),
                    token_ids.as_ptr(),
                    l0_ids.as_ptr(),
                    l0_wts.as_ptr(),
                    r,
                    router_l0.num_experts,
                    router_l0.hidden,
                    topk,
                    routed_scale,
                )
            })?,
        );
        print_stat(
            "bf16 compressor.wkv",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, comp_wkv.weight_bytes, |s| {
                kernels.bf16_row_gemv(
                    s,
                    x_h.as_ptr(),
                    comp_wkv.weight.as_ptr(),
                    out_comp.as_ptr(),
                    r,
                    comp_wkv.in_dim,
                    comp_wkv.out_dim,
                    false,
                )
            })?,
        );
        print_stat(
            "mxfp8 indexer.wq_b",
            bench_graph(stream, &kernels, &flusher, args.warmup, args.iters, idx_wq_b.weight_bytes, |s| {
                kernels.mxfp8_bmm(
                    s,
                    x_h.as_ptr(),
                    idx_wq_b.weight.as_ptr(),
                    idx_wq_b.scale.as_ptr(),
                    out_idx_wqb.as_ptr(),
                    r,
                    1,
                    idx_wq_b.in_dim,
                    idx_wq_b.out_dim,
                )
            })?,
        );
        print_stat(
            "mhc_post_collapse_norm",
            bench_graph(
                stream,
                &kernels,
                &flusher,
                args.warmup,
                args.iters,
                r * (2 * hc + 2) * hidden * 2 + mhc_l0.norm_bytes,
                |s| {
                    kernels.mhc_post_collapse_norm(
                        s,
                        x_h.as_ptr(),
                        residual_in.as_ptr(),
                        mhc_comb.as_ptr(),
                        mhc_post.as_ptr(),
                        mhc_pre.as_ptr(),
                        mhc_l0.norm_w.as_ptr(),
                        residual_out.as_ptr(),
                        layer_input.as_ptr(),
                        r,
                        hidden,
                        rms_eps,
                    )
                },
            )?,
        );
        print_stat(
            "mhc_compute_mixes",
            bench_graph(
                stream,
                &kernels,
                &flusher,
                args.warmup,
                args.iters,
                mhc_l0.mix_bytes + r * hc * hidden * 2,
                |s| {
                    kernels.mhc_compute_mixes(
                        s,
                        residual_in.as_ptr(),
                        mhc_l0.hc_fn.as_ptr(),
                        mhc_l0.hc_scale.as_ptr(),
                        mhc_l0.hc_base.as_ptr(),
                        mhc_pre.as_ptr(),
                        mhc_post.as_ptr(),
                        mhc_comb.as_ptr(),
                        r,
                        hidden,
                        hc,
                        rms_eps,
                        hc_eps,
                        hc_post_alpha,
                        sinkhorn_iters,
                    )
                },
            )?,
        );
        print_stat(
            "rms_norm",
            bench_graph(
                stream,
                &kernels,
                &flusher,
                args.warmup,
                args.iters,
                r * hidden * 4 + mhc_l0.norm_bytes,
                |s| {
                    kernels.rms_norm(
                        s,
                        x_h.as_ptr(),
                        mhc_l0.norm_w.as_ptr(),
                        layer_input.as_ptr(),
                        r,
                        hidden,
                        rms_eps,
                    )
                },
            )?,
        );
    }

    stream.destroy()?;
    println!("\nCompleted in {:.2}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = run(args) {
        eprintln!("dsv4_layer_bench failed: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
