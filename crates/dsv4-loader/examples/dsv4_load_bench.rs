// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! DeepSeek V4 Flash weight load speed microbenchmark.
//!
//! Loads a V4 Flash checkpoint for a TP rank (`config.json`, `quantize_config.json`,
//! `tokenizer.json`, dense FP8-128 / optional `wfmt` FP6 projections, unquantized/BF16 tensors,
//! DSpark MTP drafter layers, and available routed EXL3 MoE banks) and reports per-phase GB/s.
//!
//! Usage:
//!   dsv4_load_bench --model-dir <path> [--wfmt <path>] [--tp-size 2] [--tp-rank 0]
//!                   [--threads 16] [--strict] [--no-direct]

use dsv4_core::{Exl3MoePlan, ModelConfig, Result};
use dsv4_loader::{
    drop_file_page_cache, ChatTokenizer, CheckpointIndex, Dsv4ChatTokenizer, FileWeightLoader,
    Fp8Block128Weight, HostTensor, Mxfp8ShardMode, RoutedMoeBank, WeightLoader, WfmtE2m3Weight,
    WfmtOverlay,
};
use rayon::prelude::*;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct CliArgs {
    model_dir: Option<PathBuf>,
    wfmt_path: Option<PathBuf>,
    tp_size: usize,
    tp_rank: usize,
    threads: usize,
    strict_index: bool,
    prefer_direct: bool,
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let mut model_dir: Option<PathBuf> = env::var_os("DSV4_MODEL_DIR").map(PathBuf::from);
    let mut wfmt_path: Option<PathBuf> = env::var_os("DSV4_WFMT").map(PathBuf::from);
    let mut tp_size = 2usize;
    let mut tp_rank = 0usize;
    let mut threads = 16usize;
    let mut strict_index = false;
    let mut prefer_direct = true;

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
            "--threads" => {
                let v = it.next().ok_or("--threads requires a value")?;
                threads = v.parse().map_err(|_| format!("invalid --threads: {v}"))?;
            }
            "--strict" => strict_index = true,
            "--no-direct" => prefer_direct = false,
            "-h" | "--help" => {
                return Err(concat!(
                    "Usage: dsv4_load_bench --model-dir <path> [--wfmt <path>] [--tp-size 2] [--tp-rank 0]\n",
                    "                       [--threads 16] [--strict] [--no-direct]\n",
                )
                .to_owned());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(CliArgs {
        model_dir,
        wfmt_path,
        tp_size,
        tp_rank,
        threads,
        strict_index,
        prefer_direct,
    })
}

#[derive(Clone, Copy, Default)]
struct MemSnapshot {
    cached_kib: u64,
    active_file_kib: u64,
    inactive_file_kib: u64,
}

impl MemSnapshot {
    fn read_linux() -> Option<Self> {
        let raw = fs::read_to_string("/proc/meminfo").ok()?;
        let mut s = Self::default();
        for line in raw.lines() {
            let mut parts = line.split_whitespace();
            let Some(k) = parts.next() else { continue };
            let Some(v) = parts.next().and_then(|n| n.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "Cached:" => s.cached_kib = v,
                "Active(file):" => s.active_file_kib = v,
                "Inactive(file):" => s.inactive_file_kib = v,
                _ => {}
            }
        }
        Some(s)
    }
}

fn fp8_block128_bytes(w: &Fp8Block128Weight) -> usize {
    w.weight.data.len()
        + w.scale.data.len()
        + w.wgemm_fp8.len()
        + w.marlin_scales_bf16.len() * std::mem::size_of::<u16>()
}

fn wfmt_e2m3_bytes(w: &WfmtE2m3Weight) -> usize {
    w.wgemm_codes.len()
        + w.wgemm_shifts.len()
        + w.scale_e8m0.data.len()
        + w.marlin_scales_bf16.len() * std::mem::size_of::<u16>()
}

fn routed_bank_bytes(b: &RoutedMoeBank) -> usize {
    (b.w13_trellis.len() + b.w2_trellis.len()) * std::mem::size_of::<i16>()
        + (b.w13_suh.len() + b.w13_svh.len() + b.w2_suh.len() + b.w2_svh.len())
            * std::mem::size_of::<u16>()
}

struct PhaseReport {
    name: &'static str,
    items: usize,
    bytes: usize,
    secs: f64,
}

fn run_load_bench(args: &CliArgs, model_dir: &Path) -> Result<()> {
    let loader = FileWeightLoader::new(args.tp_size, args.tp_rank)?
        .with_threads(args.threads)
        .with_direct_io(args.prefer_direct);

    let mem_before = MemSnapshot::read_linux();
    let t_total_start = Instant::now();
    let mut phases: Vec<PhaseReport> = Vec::new();
    let mut checksum: u64 = 0;

    // 1. Metadata, plan, index, and tokenizer.
    let t_meta = Instant::now();
    let cfg: ModelConfig = loader.load_config(model_dir)?;
    let plan: Exl3MoePlan = loader.load_exl3_plan(model_dir, &cfg)?;
    let overlay: Option<WfmtOverlay> = args
        .wfmt_path
        .as_ref()
        .map(|p| WfmtOverlay::open(p))
        .transpose()?;
    let idx = if args.strict_index {
        CheckpointIndex::open(model_dir)?
    } else {
        CheckpointIndex::open_allowing_partial(model_dir)?
    };
    let tok = Dsv4ChatTokenizer::from_model_dir(model_dir)?;
    let meta_secs = t_meta.elapsed().as_secs_f64();
    let shards = idx.unique_shards();
    if !idx.skipped_shards().is_empty() {
        eprintln!(
            "[warn] open_allowing_partial skipped {} missing/truncated shards",
            idx.skipped_shards().len(),
        );
    }
    println!(
        "Model: hidden={}, layers={}, experts={}, tp={}/{}, shards_total={}, shards_skipped={}, vocab={}, direct_io={}, wfmt={}",
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.n_routed_experts,
        args.tp_rank,
        args.tp_size,
        shards.len(),
        idx.skipped_shards().len(),
        tok.vocab_size(),
        args.prefer_direct,
        overlay.is_some(),
    );
    phases.push(PhaseReport {
        name: "Index + plan + tokenizer",
        items: shards.len(),
        bytes: 0,
        secs: meta_secs,
    });

    // Discover which layers have routed MoE experts present locally.
    let mut routed_layers_present = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        let probe = format!("model.layers.{l}.mlp.experts.0.gate_proj.trellis");
        let alt = format!("layers.{l}.ffn.experts.0.w1.trellis");
        if idx.is_tensor_available(&probe) || idx.is_tensor_available(&alt) {
            routed_layers_present.push(l);
        }
    }

    // 2. Unquantized / BF16 / F32 tensors (embed + head + norms + routers + mHC).
    let t_unq = Instant::now();
    let mut unq_specs: Vec<(String, Option<usize>)> = Vec::new();
    for (name, axis) in [
        ("model.embed_tokens.weight", None),
        ("model.norm.weight", None),
        ("lm_head.weight", Some(0)),
    ] {
        if idx.is_tensor_available(name) {
            unq_specs.push((name.to_owned(), axis));
        }
    }
    for l in 0..cfg.num_hidden_layers {
        for (suffix, axis) in [
            ("input_layernorm.weight", None),
            ("post_attention_layernorm.weight", None),
            ("self_attn.q_a_layernorm.weight", None),
            ("self_attn.kv_a_layernorm.weight", None),
            ("mlp.gate.weight", None),
            ("mlp.gate.e_score_correction_bias", None),
        ] {
            let full = format!("model.layers.{l}.{suffix}");
            if idx.is_tensor_available(&full) {
                unq_specs.push((full, axis));
            }
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .map_err(|e| dsv4_core::EngineError::Io {
            path: "<bench_pool>".to_owned(),
            reason: e.to_string(),
        })?;

    let unq_tensors: Vec<HostTensor> = pool.install(|| {
        unq_specs
            .par_iter()
            .map(|(name, axis)| loader.load_tensor_tp_slice(&idx, name, *axis))
            .collect::<Result<Vec<_>>>()
    })?;
    let unq_secs = t_unq.elapsed().as_secs_f64();
    let unq_bytes: usize = unq_tensors.iter().map(|t| t.data.len()).sum();
    for t in &unq_tensors {
        if let Some(&b) = t.data.first() {
            checksum = checksum.wrapping_add(u64::from(b));
        }
    }
    phases.push(PhaseReport {
        name: "Unquantized / BF16 / F32",
        items: unq_tensors.len(),
        bytes: unq_bytes,
        secs: unq_secs,
    });

    // 3. Dense FP8-128 / WFMT projections across all backbone layers.
    let t_dense = Instant::now();
    let dense_bytes_acc = AtomicU64::new(0);
    let dense_count_acc = AtomicU64::new(0);
    let dense_items: Vec<(usize, String, Mxfp8ShardMode)> = (0..cfg.num_hidden_layers)
        .flat_map(|l| {
            [
                (l, format!("model.layers.{l}.self_attn.q_a_proj"), Mxfp8ShardMode::Replicated),
                (l, format!("model.layers.{l}.self_attn.q_b_proj"), Mxfp8ShardMode::ColumnParallel),
                (l, format!("model.layers.{l}.self_attn.kv_a_proj_with_mqa"), Mxfp8ShardMode::Replicated),
                (l, format!("model.layers.{l}.self_attn.o_proj"), Mxfp8ShardMode::RowParallel),
                (l, format!("model.layers.{l}.mlp.shared_experts.gate_proj"), Mxfp8ShardMode::ColumnParallel),
                (l, format!("model.layers.{l}.mlp.shared_experts.up_proj"), Mxfp8ShardMode::ColumnParallel),
                (l, format!("model.layers.{l}.mlp.shared_experts.down_proj"), Mxfp8ShardMode::RowParallel),
            ]
        })
        .filter(|(_, p, _)| idx.is_tensor_available(&format!("{p}.weight")))
        .collect();

    pool.install(|| -> Result<()> {
        dense_items
            .par_iter()
            .try_for_each(|(_, prefix, mode)| -> Result<()> {
                let w_key = format!("{prefix}.weight");
                let bytes = if overlay.as_ref().is_some_and(|o| o.has_e2m3(&w_key)) {
                    let w = loader.load_wfmt_e2m3(&idx, overlay.as_ref().unwrap(), prefix, *mode)?;
                    wfmt_e2m3_bytes(&w)
                } else {
                    let w = loader.load_fp8_block128(&idx, prefix, *mode)?;
                    fp8_block128_bytes(&w)
                };
                dense_bytes_acc.fetch_add(bytes as u64, Ordering::Relaxed);
                dense_count_acc.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
    })?;
    let dense_secs = t_dense.elapsed().as_secs_f64();
    let dense_bytes = dense_bytes_acc.load(Ordering::Relaxed) as usize;
    phases.push(PhaseReport {
        name: "Dense FP8/WFMT projections",
        items: dense_count_acc.load(Ordering::Relaxed) as usize,
        bytes: dense_bytes,
        secs: dense_secs,
    });

    // 4. Optional DSpark MTP drafter layers (if present in the checkpoint).
    if cfg.num_nextn_predict_layers > 0 && idx.is_tensor_available("mtp.0.main_norm.weight") {
        let t_mtp = Instant::now();
        let mtp = loader.load_dsv4_mtp(&idx, model_dir, &cfg, &plan)?;
        let mtp_secs = t_mtp.elapsed().as_secs_f64();
        let mut mtp_bytes = fp8_block128_bytes(&mtp.main_proj_fp8)
            + mtp.main_norm.data.len()
            + mtp.final_norm.data.len()
            + mtp.markov_embed.data.len()
            + mtp.markov_head.data.len()
            + mtp.hc_head_fn.data.len()
            + mtp.hc_head_base.data.len()
            + mtp.hc_head_scale.data.len()
            + mtp.confidence_proj.as_ref().map_or(0, |t| t.data.len());
        for ml in &mtp.layers {
            mtp_bytes += fp8_block128_bytes(&ml.wo_a)
                + fp8_block128_bytes(&ml.wq_a)
                + fp8_block128_bytes(&ml.wkv)
                + fp8_block128_bytes(&ml.wq_b)
                + fp8_block128_bytes(&ml.wo_b)
                + fp8_block128_bytes(&ml.shared_w1)
                + fp8_block128_bytes(&ml.shared_w2)
                + fp8_block128_bytes(&ml.shared_w3)
                + routed_bank_bytes(&ml.moe_bank)
                + ml.norms_and_mhc.values().map(|t| t.data.len()).sum::<usize>();
            if let Some(&x) = ml.moe_bank.w13_trellis.first() {
                checksum = checksum.wrapping_add(x as u64);
            }
        }
        phases.push(PhaseReport {
            name: "DSpark MTP drafter",
            items: mtp.layers.len(),
            bytes: mtp_bytes,
            secs: mtp_secs,
        });
    }

    // 5. Routed EXL3 MoE banks.
    let t_moe = Instant::now();
    let mut routed_bytes = 0usize;
    let mut retained_banks: Vec<RoutedMoeBank> = Vec::new();
    for &l in &routed_layers_present {
        let hf_probe = format!("model.layers.{l}.mlp.experts.0.gate_proj.trellis");
        let prefix = if idx.is_tensor_available(&hf_probe) {
            format!("model.layers.{l}.mlp.experts")
        } else {
            format!("layers.{l}.ffn.experts")
        };
        let bank = loader.load_routed_moe_bank(&idx, &plan, l, &prefix, None)?;
        let b_bytes = routed_bank_bytes(&bank);
        routed_bytes += b_bytes;
        if let Some(&x) = bank.w13_trellis.first() {
            checksum = checksum.wrapping_add(x as u64);
        }
        if retained_banks.len() < 4 {
            retained_banks.push(bank);
        }
    }
    let moe_secs = t_moe.elapsed().as_secs_f64();
    phases.push(PhaseReport {
        name: "Routed EXL3 MoE banks",
        items: routed_layers_present.len(),
        bytes: routed_bytes,
        secs: moe_secs,
    });

    let total_secs = t_total_start.elapsed().as_secs_f64();
    let total_bytes: usize = phases.iter().map(|p| p.bytes).sum();
    let mem_after = MemSnapshot::read_linux();

    println!();
    println!(
        "{:<34} | {:>6} | {:>9} | {:>8} | {:>9}",
        "Load Phase", "Items", "Rank GiB", "Time (s)", "Rank GB/s"
    );
    println!("{}", "-".repeat(78));
    for p in &phases {
        let gib = (p.bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let gbps = if p.secs > 0.0 {
            (p.bytes as f64) / (1e9 * p.secs)
        } else {
            0.0
        };
        println!(
            "{:<34} | {:>6} | {:>9.3} | {:>8.3} | {:>9.2}",
            p.name, p.items, gib, p.secs, gbps
        );
    }
    println!("{}", "-".repeat(78));
    let total_gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let total_gbps = (total_bytes as f64) / (1e9 * total_secs);
    println!(
        "{:<34} | {:>6} | {:>9.3} | {:>8.3} | {:>9.2}  (checksum={checksum})",
        "TOTAL LOADED",
        routed_layers_present.len(),
        total_gib,
        total_secs,
        total_gbps
    );

    if let (Some(b), Some(a)) = (mem_before, mem_after) {
        let d_cached = (a.cached_kib as i64 - b.cached_kib as i64) as f64 / 1024.0;
        let d_act = (a.active_file_kib as i64 - b.active_file_kib as i64) as f64 / 1024.0;
        let d_inact = (a.inactive_file_kib as i64 - b.inactive_file_kib as i64) as f64 / 1024.0;
        println!(
            "Page-cache delta: Cached={:+.1} MiB, Active(file)={:+.1} MiB, Inactive(file)={:+.1} MiB",
            d_cached, d_act, d_inact
        );
    }

    for shard in &shards {
        drop_file_page_cache(shard);
    }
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
    let Some(ref model_dir) = args.model_dir else {
        eprintln!("--model-dir <path> (or DSV4_MODEL_DIR) is required");
        return ExitCode::from(2);
    };
    if let Err(e) = run_load_bench(&args, model_dir) {
        eprintln!("Load bench failed: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
