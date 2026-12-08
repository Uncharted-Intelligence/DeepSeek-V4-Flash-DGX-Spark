// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::attn_kernels::LiveAttentionKernels;
use super::bridge::GpuStepBridge;
use super::config::{
    advise_dontneed_model_dir, effective_free_kv_bytes, linux_proc_meminfo_bytes,
    offset_rendezvous_port, resolve_boot_num_spec_tokens_with_draft, LiveBootSummary,
    LiveEngineOptions, BYTES_PER_GIB,
};
use super::control_slab::{HostStagingScratch, PinnedControlSlab};
use super::cuda_ops::RealCudaGraphOps;
use super::exl3_kernels::LiveExl3Kernels;
use super::gpu_memory::{KvSourcePoolInfo, OwnedGpuMemory};
use super::profiler::StepTimingProfiler;
use super::weights_load::{
    load_backbone_layer, load_drafter_weights, load_lm_head, WeightLoadPolicy,
};
use crate::arena::ScratchArena;
use crate::cuda_graph::{CudaGraphOps, CudaGraphRunner};
use crate::drafter::DsparkDrafter;
use crate::kv_cache::{KvCacheManager, KvPoolGeometry};
use crate::pipeline::{profile_timing_enabled, Dsv4Pipeline, LM_HEAD_AG_CHUNK_ROWS};
use crate::runtime::{Dsv4Engine, UnusedLogitsBackend, CONFGATE_LOG_ENV_VAR};
use crate::scheduler::{
    Scheduler, SchedulerConfig, DEFAULT_DECODE_YIELD_CHUNK_SIZE, DEFAULT_PREFILL_CHUNK_SIZE,
};
use crate::swa_cache::{compute_swa_page_cache_capacity, parse_swa_page_cache_mb_env, SwaPageCache};
use crate::tp::{LocalTpChannel, TcpRendezvousChannel, TpControlChannel};
use crate::weights::{HcHeadWeights, ModelWeights};
use dsv4_attn::{AttentionKernels, AttnWorkspaceConfig, CudaAttentionKernels};
use dsv4_comm::{CommBackend, NoopComm, RoceConfig, RoceOneshotComm};
use dsv4_core::{
    DType, DevicePtr, EngineConfig, EngineError, MetricsRegistry, ModelConfig, Result,
    INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};
use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer, PinnedBuffer};
use dsv4_exl3::Exl3Kernels;
use dsv4_loader::{ChatTokenizer, CheckpointIndex, Dsv4ChatTokenizer, FileWeightLoader, WeightLoader, WfmtOverlay};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Boots a complete real-weight GPU `Dsv4Engine` from `opts.engine_cfg.model_dir`.
///
/// Works for both `tp_size == 1` (`LocalTpChannel` + `NoopComm`) and `tp_size >= 2`
/// (`TcpRendezvousChannel` on `port` + `RoceOneshotComm` on `port + 1`).
pub fn boot_live_engine(
    opts: LiveEngineOptions,
) -> Result<(Dsv4Engine, LiveBootSummary, Arc<MetricsRegistry>)> {
    opts.validate()?;
    let t_boot = Instant::now();
    let cfg_in = opts.engine_cfg.clone();
    let tp_size = cfg_in.tp_size;
    let tp_rank = cfg_in.tp_rank;
    let model_dir = cfg_in.model_dir.clone();

    dsv4_cuda::set_device(opts.device)?;
    let (free_init, total_mem) = dsv4_cuda::mem_info()?;
    tracing::info!(
        device = opts.device,
        tp_size,
        tp_rank,
        free_gib = format_args!("{:.2}", free_init as f64 / BYTES_PER_GIB),
        total_gib = format_args!("{:.2}", total_mem as f64 / BYTES_PER_GIB),
        model_dir = %model_dir.display(),
        coschedule_side_stream = opts.coschedule_side_stream,
        green_ctx_sms_req = opts.green_ctx_sms,
        pm_qos_us = ?opts.pm_qos_us,
        "booting live DeepSeek V4 Flash GPU engine"
    );

    // 1. Load configs, plan, tokenizer, and verified safetensors index.
    let loader = FileWeightLoader::new(tp_size, tp_rank)?;
    let model_cfg = loader.load_config(&model_dir)?;
    let ext_cfg = loader.load_extended_config(&model_dir)?;
    let mut opts = opts;
    if opts.prefill_chunk_size == DEFAULT_PREFILL_CHUNK_SIZE {
        opts.prefill_chunk_size = 8192;
    }
    let plan = loader.load_exl3_plan(&model_dir, &model_cfg)?;
    let index = CheckpointIndex::open(&model_dir)?;
    let wfmt_overlay = opts.wfmt_path.as_deref().map(WfmtOverlay::open).transpose()?;
    let tokenizer: Arc<dyn ChatTokenizer> = Arc::new(Dsv4ChatTokenizer::from_model_dir(&model_dir)?);

    // 2. Connect TP control plane (`port`) and RoCE collective backend (`port + 1`) when `tp_size > 1`.
    let (tcp_channel, tp_channel): (Option<Arc<TcpRendezvousChannel>>, Arc<dyn TpControlChannel>) =
        if tp_size > 1 {
            let rv = opts
                .rendezvous
                .as_deref()
                .expect("validated rendezvous for tp_size > 1");
            let ch = Arc::new(TcpRendezvousChannel::connect(tp_size, tp_rank, rv)?);
            (Some(Arc::clone(&ch)), ch as Arc<dyn TpControlChannel>)
        } else {
            (None, Arc::new(LocalTpChannel))
        };

    let n_spec = resolve_boot_num_spec_tokens_with_draft(
        opts.enable_spec,
        model_cfg.num_nextn_predict_layers,
        ext_cfg.dspark_block_size,
        opts.draft_tokens,
        opts.confgate_fixed_cap,
    );
    let max_graph_bucket = cfg_in.decode_graph_sizes.iter().copied().max().unwrap_or(24);
    let eff_verify_cap = opts.max_verify_rows.max(cfg_in.max_num_seqs);
    let max_verify_rows = cfg_in
        .max_num_seqs
        .saturating_mul(n_spec.saturating_add(1))
        .min(eff_verify_cap)
        .max(max_graph_bucket.min(eff_verify_cap));
    let max_rows = opts.prefill_chunk_size.max(max_verify_rows);

    let idx_col_parallel_active = tp_size > 1
        && model_cfg.index_n_heads % tp_size == 0
        && ((model_cfg.index_n_heads / tp_size) * model_cfg.index_head_dim) % 32 == 0;

    let local_vocab = model_cfg.vocab_size.div_ceil(tp_size);
    let (roce_comm, comm): (Option<Arc<RoceOneshotComm>>, Arc<dyn CommBackend>) = init_comm_backend(
        &opts,
        &model_cfg,
        tp_size,
        tp_rank,
        max_rows,
        local_vocab,
        idx_col_parallel_active,
        tcp_channel.as_ref(),
    )?;

    // 3. Create CUDA streams, Green Context side stream, and preallocate static scratch arena.
    let graph_ops = Arc::new(RealCudaGraphOps::new_with_side_sms(
        opts.device,
        opts.green_ctx_sms,
    )?);
    let green_ctx_active = graph_ops.is_green_ctx();
    let green_ctx_sms = graph_ops.green_ctx_sms();

    let mut owned = OwnedGpuMemory::new();
    let arena_probe = ScratchArena::plan_with_verify_cap(
        &model_cfg,
        &cfg_in,
        max_rows,
        n_spec.max(1),
        Some(eff_verify_cap),
        DevicePtr(0x1000),
    )?;
    let arena_dev_base = owned.alloc_zeroed(arena_probe.device_bytes)?;
    let arena = ScratchArena::plan_with_verify_cap(
        &model_cfg,
        &cfg_in,
        max_rows,
        n_spec.max(1),
        Some(eff_verify_cap),
        arena_dev_base,
    )?;

    // Upload one-time constant FP32 identity matrix for pure mHC collapse+RMSNorm.
    let id_mhc = ScratchArena::init_identity_mhc_host(arena.dims.max_rows, model_cfg.hc_mult);
    dsv4_cuda::memcpy_h2d_async(
        arena.backbone.mhc_identity_comb,
        bytemuck::cast_slice(&id_mhc),
        graph_ops.main_stream(),
    )?;
    graph_ops.main_stream().sync()?;

    // 4. Allocate compact SWA ring buffers (40 backbone + 3 drafter) & per-layer cr>1 compressor rings.
    let swa_ring_pages_per_seq = (opts.prefill_chunk_size + model_cfg.sliding_window + 16)
        .div_ceil(SWA_PAGE_TOKENS)
        .max(8);
    let swa_ring_tokens_per_seq = swa_ring_pages_per_seq * SWA_PAGE_TOKENS;
    let swa_layer_bytes =
        cfg_in.max_num_seqs * swa_ring_tokens_per_seq * SWA_KV_BYTES_PER_TOKEN;

    let mut swa_caches: Vec<DevicePtr> = Vec::with_capacity(
        model_cfg.num_hidden_layers + model_cfg.num_nextn_predict_layers,
    );

    // 5. Load all real checkpoint weights directly onto GPU (dropping host tensors per layer).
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

    let policy = WeightLoadPolicy::from_env(tp_size, tp_rank, idx_col_parallel_active, swa_layer_bytes);
    let (lm_head, v4_fp8_head_host) = load_lm_head(&mut owned, &loader, &index, &policy, n_spec)?;

    let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
    for lid in 0..model_cfg.num_hidden_layers {
        layers.push(load_backbone_layer(
            &mut owned,
            &loader,
            &index,
            &plan,
            wfmt_overlay.as_ref(),
            &model_cfg,
            &cfg_in,
            &policy,
            &mut swa_caches,
            lid,
        )?);
    }

    // 6. Optional 3-layer DSpark MTP drafter loading.
    let loaded_drafter = load_drafter_weights(
        &mut owned,
        &loader,
        &index,
        &model_dir,
        &plan,
        &model_cfg,
        &cfg_in,
        &opts,
        &policy,
        lm_head,
        v4_fp8_head_host,
        ext_cfg.dspark_noise_token_id,
        n_spec,
        &mut swa_caches,
    )?;

    // 7. Initialize SM121 EXL3 & Attention kernel workspaces (preallocating indexer scratch before CUDA Graph capture!).
    let live_exl3 = Arc::new(LiveExl3Kernels::new(
        opts.device,
        &model_cfg,
        max_rows,
        tp_size,
        graph_ops.side_stream(),
    )?);
    let exl3_main = live_exl3.main_cuda();
    let exl3: Arc<dyn Exl3Kernels> = live_exl3;

    let mut attn_ws_cfg = AttnWorkspaceConfig::from_model_config(
        &model_cfg,
        tp_size,
        max_rows,
        cfg_in.max_num_seqs,
        cfg_in.max_model_len,
    )?;
    if n_spec > 0 {
        attn_ws_cfg = attn_ws_cfg.with_num_spec_tokens(n_spec);
    }
    let cuda_attn = Arc::new(CudaAttentionKernels::new(attn_ws_cfg)?);
    cuda_attn.reserve_indexer_scratch_subbatched(max_verify_rows, cfg_in.max_model_len, 1)?;
    let attn: Arc<dyn AttentionKernels> = Arc::new(LiveAttentionKernels::new(cuda_attn));

    // 7b. Allocate single fixed contiguous device slab for `#6a` SWA prefix page cache.
    let swa_page_stride = SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN;
    let swa_slab_slot_bytes = swa_caches.len().saturating_mul(swa_page_stride);
    let swa_cache_budget_mb = parse_swa_page_cache_mb_env();
    let (local_swa_cache_pages, _) =
        compute_swa_page_cache_capacity(swa_cache_budget_mb, swa_caches.len(), swa_page_stride);
    let swa_cache_pages = if tp_size > 1 {
        tp_channel.sync_min_usize(local_swa_cache_pages)?
    } else {
        local_swa_cache_pages
    };
    let swa_cache_bytes = swa_cache_pages.saturating_mul(swa_slab_slot_bytes);
    let swa_cache_slab = if swa_cache_bytes > 0 {
        owned.alloc_zeroed(swa_cache_bytes)?
    } else {
        DevicePtr::NULL
    };
    tracing::info!(
        swa_cache_budget_mb,
        swa_cache_pages,
        swa_cache_mib = format_args!("{:.2}", swa_cache_bytes as f64 / (1024.0 * 1024.0)),
        swa_layers = swa_caches.len(),
        "preallocated bounded async SWA prefix page cache device slab"
    );

    // 8. Measure free unified/GPU memory and allocate paged KV pools.
    let (num_blocks, total_mem_now, kv_source_pools) = allocate_kv_pools(
        &opts,
        &cfg_in,
        &model_cfg,
        &model_dir,
        tp_size,
        tp_rank,
        &*tp_channel,
        roce_comm.as_ref(),
        &graph_ops,
        &mut owned,
        &mut layers,
    )?;

    // Align `KvPoolGeometry::num_blocks` with the exact physical page count allocated on GPU.
    let probe_geom = KvPoolGeometry::from_configs(
        &model_cfg,
        &EngineConfig {
            kv_cache_budget_bytes: usize::MAX / 4,
            ..cfg_in.clone()
        },
    )?;
    let exact_kv_budget_bytes = probe_geom
        .fixed_reserved_bytes
        .saturating_add(num_blocks * probe_geom.bytes_per_block);
    let engine_cfg = EngineConfig {
        kv_cache_budget_bytes: exact_kv_budget_bytes,
        ..cfg_in
    };
    let kv_geom = KvPoolGeometry::from_configs(&model_cfg, &engine_cfg)?;
    let kv_cache = KvCacheManager::new(kv_geom);

    let weights = Arc::new(ModelWeights {
        embed_tokens,
        layers,
        final_norm_w,
        hc_head,
        lm_head,
        drafter: loaded_drafter.weights,
    });

    let graph_runner = CudaGraphRunner::new(
        Arc::clone(&graph_ops) as Arc<dyn CudaGraphOps>,
        &engine_cfg,
        opts.enable_cuda_graphs,
    );
    let drafter = match loaded_drafter.confgate_cfg {
        Some(cg) => Some(
            DsparkDrafter::new(
                model_cfg.clone(),
                engine_cfg.clone(),
                cg,
                Arc::clone(&weights),
                arena.clone(),
                Arc::clone(&exl3),
                Arc::clone(&attn),
                Arc::clone(&comm),
                &graph_runner,
            )?
            .with_defer_sequential_markov(true),
        ),
        None => None,
    };
    let profile_timing = profile_timing_enabled();
    let pipeline = Dsv4Pipeline::new(
        model_cfg.clone(),
        engine_cfg.clone(),
        weights,
        arena.clone(),
        exl3,
        attn,
        Arc::clone(&comm),
        graph_runner,
    )?
    .with_dspark_target_layer_ids(&ext_cfg.dspark_target_layer_ids)?
    .with_coschedule_side_stream(opts.coschedule_side_stream)
    .with_profile_timing(profile_timing)
    .with_eos_token_id(Some(tokenizer.eos_token_id() as usize));

    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, n_spec);
    sched_cfg.prefill_chunk_size = opts.prefill_chunk_size;
    sched_cfg.decode_yield_prefill_chunk_size =
        if opts.decode_yield_chunk_size == DEFAULT_DECODE_YIELD_CHUNK_SIZE {
            2048.min(opts.prefill_chunk_size.max(1))
        } else {
            opts.decode_yield_chunk_size
        };
    sched_cfg.batch_prefill_enabled = true;
    sched_cfg.max_verify_rows = eff_verify_cap;
    sched_cfg.max_indexer_logits_elems = None;
    sched_cfg.sliding_window = model_cfg.sliding_window;
    let scheduler = Scheduler::new(sched_cfg, kv_cache, Arc::clone(&metrics));

    let arena_device_bytes = arena.device_bytes;
    let bridge = build_step_bridge(
        owned,
        &model_cfg,
        &engine_cfg,
        arena,
        &graph_ops,
        swa_cache_slab,
        swa_page_stride,
        swa_slab_slot_bytes,
        swa_cache_pages,
        exl3_main,
        lm_head,
        comm,
        roce_comm,
        tp_size,
        tp_rank,
        local_vocab,
        num_blocks,
        swa_ring_pages_per_seq,
        swa_ring_tokens_per_seq,
        swa_caches,
        kv_source_pools,
        loaded_drafter.markov_embed_host,
        loaded_drafter.markov_head_dev,
        max_rows,
        profile_timing,
    )?;

    let mut engine = Dsv4Engine::new(
        pipeline,
        drafter,
        scheduler,
        Arc::clone(&tp_channel),
        tokenizer,
        Arc::new(UnusedLogitsBackend),
        Arc::clone(&metrics),
    )
    .with_live_bridge(bridge);
    if tp_rank == 0 {
        if let Some(log_path) = std::env::var(CONFGATE_LOG_ENV_VAR)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
        {
            tracing::info!(
                env = CONFGATE_LOG_ENV_VAR,
                path = %log_path,
                "enabling rank-0 B=1 DSpark confgate shadow log"
            );
            engine = engine.with_conf_log_path(&log_path)?;
        }
    }

    // Final TCP barrier after KV zeroing so Rank 0 never accepts HTTP traffic and issues
    // Step-1 RoCE collectives before worker ranks finish allocating KV pools.
    if tp_size > 1 {
        tp_channel.barrier()?;
    }

    let (free_final, _) = dsv4_cuda::mem_info()?;
    let (_, mem_avail_final_opt) = linux_proc_meminfo_bytes();
    let summary = LiveBootSummary {
        load_secs: t_boot.elapsed().as_secs_f64(),
        free_mem_gib: free_final as f64 / BYTES_PER_GIB,
        total_mem_gib: total_mem_now as f64 / BYTES_PER_GIB,
        kv_num_blocks: num_blocks,
        kv_token_capacity: num_blocks * SWA_PAGE_TOKENS,
        swa_ring_pages_per_seq,
        arena_device_bytes,
        prefill_chunk_size: opts.prefill_chunk_size,
        decode_yield_chunk_size: opts.decode_yield_chunk_size,
        enable_cuda_graphs: opts.enable_cuda_graphs,
        enable_spec: n_spec > 0,
        tp_size,
        tp_rank,
        green_ctx_active,
        green_ctx_sms,
    };

    tracing::info!(
        load_secs = format_args!("{:.2}", summary.load_secs),
        free_mem_gib = format_args!("{:.2}", summary.free_mem_gib),
        mem_avail_gib = format_args!(
            "{:.2}",
            mem_avail_final_opt
                .map(|b| b as f64 / BYTES_PER_GIB)
                .unwrap_or(summary.free_mem_gib)
        ),
        total_mem_gib = format_args!("{:.2}", summary.total_mem_gib),
        arena_gib = format_args!("{:.3}", summary.arena_device_bytes as f64 / BYTES_PER_GIB),
        prefill_chunk_size = summary.prefill_chunk_size,
        decode_yield_chunk_size = summary.decode_yield_chunk_size,
        kv_blocks = summary.kv_num_blocks,
        kv_tokens = summary.kv_token_capacity,
        swa_ring_pages = summary.swa_ring_pages_per_seq,
        cuda_graphs = summary.enable_cuda_graphs,
        spec_decode = summary.enable_spec,
        green_ctx = summary.green_ctx_active,
        green_sms = summary.green_ctx_sms,
        "DeepSeek V4 Flash live GPU engine ready"
    );

    Ok((engine, summary, metrics))
}

#[allow(clippy::too_many_arguments)]
fn init_comm_backend(
    opts: &LiveEngineOptions,
    model_cfg: &ModelConfig,
    tp_size: usize,
    tp_rank: usize,
    max_rows: usize,
    local_vocab: usize,
    idx_col_parallel_active: bool,
    tcp_channel: Option<&Arc<TcpRendezvousChannel>>,
) -> Result<(Option<Arc<RoceOneshotComm>>, Arc<dyn CommBackend>)> {
    if tp_size <= 1 {
        return Ok((None, Arc::new(NoopComm)));
    }
    let rv = opts
        .rendezvous
        .as_deref()
        .expect("validated rendezvous for tp_size > 1");
    let roce_rv = offset_rendezvous_port(rv, 1)?;
    let mut roce_cfg = RoceConfig::new(tp_size, tp_rank, roce_rv);
    roce_cfg.hca_names = opts.roce_hcas.clone();
    roce_cfg.gid_index = opts.roce_gid_index;
    roce_cfg.isolate_proxy_cpu = opts.isolate_proxy_cpu;
    roce_cfg.bootstrap_timeout = std::time::Duration::from_secs(60);
    let idx_col_par_ag_bytes = if idx_col_parallel_active {
        let raw = max_rows * (model_cfg.index_n_heads / tp_size) * (model_cfg.index_head_dim + 4);
        (raw + 15) & !15
    } else {
        0
    };
    roce_cfg.max_bytes =
        (max_rows * model_cfg.hidden_size * 2).max(dsv4_comm::DEFAULT_MAX_BYTES);
    roce_cfg.max_gather_bytes = (LM_HEAD_AG_CHUNK_ROWS * local_vocab * 2)
        .max(idx_col_par_ag_bytes)
        .max(dsv4_comm::DEFAULT_MAX_GATHER_BYTES);
    let roce = Arc::new(RoceOneshotComm::new(&roce_cfg)?);
    if let Some(tcp_ch) = tcp_channel {
        tcp_ch.attach_roce_ctrl(Arc::clone(&roce));
    }
    let backend: Arc<dyn CommBackend> = Arc::clone(&roce) as Arc<dyn CommBackend>;
    Ok((Some(roce), backend))
}

#[allow(clippy::too_many_arguments)]
fn allocate_kv_pools(
    opts: &LiveEngineOptions,
    cfg_in: &EngineConfig,
    model_cfg: &ModelConfig,
    model_dir: &std::path::Path,
    tp_size: usize,
    tp_rank: usize,
    tp_channel: &dyn TpControlChannel,
    roce_comm: Option<&Arc<RoceOneshotComm>>,
    graph_ops: &RealCudaGraphOps,
    owned: &mut OwnedGpuMemory,
    layers: &mut [crate::weights::BackboneLayerWeights],
) -> Result<(usize, usize, Vec<KvSourcePoolInfo>)> {
    let (free_pre_fadvise, _) = dsv4_cuda::mem_info()?;
    let advised_files = advise_dontneed_model_dir(model_dir);
    let (cuda_free_before_kv, total_mem_now) = dsv4_cuda::mem_info()?;
    let (mem_total_opt, mem_avail_opt) = linux_proc_meminfo_bytes();
    let free_before_kv =
        effective_free_kv_bytes(cuda_free_before_kv, total_mem_now, mem_total_opt, mem_avail_opt);
    let cuda_free_gib = cuda_free_before_kv as f64 / BYTES_PER_GIB;
    let mem_avail_gib = mem_avail_opt.map(|b| b as f64 / BYTES_PER_GIB);
    tracing::info!(
        advised_files,
        reclaimed_gib = format_args!(
            "{:.2}",
            cuda_free_before_kv.saturating_sub(free_pre_fadvise) as f64 / BYTES_PER_GIB
        ),
        cuda_free_gib = format_args!("{:.2}", cuda_free_gib),
        mem_avail_gib = format_args!("{:.2}", mem_avail_gib.unwrap_or(cuda_free_gib)),
        effective_free_gib = format_args!("{:.2}", free_before_kv as f64 / BYTES_PER_GIB),
        kv_headroom_gib = format_args!("{:.2}", opts.kv_headroom_gib),
        "measured free unified/GPU memory before KV pool sizing"
    );
    let headroom_bytes = (opts.kv_headroom_gib * BYTES_PER_GIB) as usize;
    if free_before_kv <= headroom_bytes {
        return Err(EngineError::Capacity(format!(
            "effective free unified/GPU memory ({:.2} GiB; cuda_free={:.2} GiB, mem_avail={}) <= required kv_headroom_gib ({:.2} GiB); refusing to allocate KV cache and risk swap thrash",
            free_before_kv as f64 / BYTES_PER_GIB,
            cuda_free_gib,
            mem_avail_gib
                .map(|g| format!("{g:.2} GiB"))
                .unwrap_or_else(|| "n/a".to_owned()),
            opts.kv_headroom_gib
        )));
    }
    let max_safe_paged_bytes = (free_before_kv - headroom_bytes).min(cfg_in.kv_cache_budget_bytes);

    let mut bytes_per_block = 0usize;
    let mut source_layer_specs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for &lid in &model_cfg.kv_source_layer_ids {
        let cr = model_cfg.compress_ratio(lid).max(1);
        let states_per_block = SWA_PAGE_TOKENS.div_ceil(cr);
        let kv_page_bytes = states_per_block * SWA_KV_BYTES_PER_TOKEN;
        let idx_page_bytes = if model_cfg.is_index_source(lid) {
            states_per_block * INDEXER_K_BYTES_PER_ROW
        } else {
            0
        };
        bytes_per_block += kv_page_bytes + idx_page_bytes;
        source_layer_specs.push((lid, states_per_block, kv_page_bytes, idx_page_bytes));
    }
    let local_num_blocks = max_safe_paged_bytes / bytes_per_block.max(1);
    let num_blocks = if tp_size > 1 {
        let agreed = tp_channel.sync_min_usize(local_num_blocks)?;
        if let Some(roce) = roce_comm {
            const BOOT_ROCE_MAGIC: u32 = 0x5634_3142;
            let local_word = [
                agreed.min(u32::MAX as usize) as u32,
                tp_rank as u32,
                BOOT_ROCE_MAGIC,
                0u32,
            ];
            let send_dev = DeviceBuffer::from_slice(&local_word)?;
            let recv_dev = DeviceBuffer::alloc_zeroed(tp_size * 16)?;
            roce.all_gather_bytes(
                graph_ops.main_stream(),
                send_dev.as_ptr(),
                recv_dev.as_ptr(),
                16,
            )?;
            graph_ops.main_stream().sync()?;
            roce.check_health()?;
            let gathered: Vec<u32> = recv_dev.copy_to_vec(tp_size * 4)?;
            for r in 0..tp_size {
                let got_blocks = gathered[r * 4] as usize;
                let got_rank = gathered[r * 4 + 1] as usize;
                let got_magic = gathered[r * 4 + 2];
                if got_magic != BOOT_ROCE_MAGIC || got_rank != r || got_blocks != agreed {
                    return Err(EngineError::Comm {
                        op: "boot_roce_verify".to_owned(),
                        reason: format!(
                            "post-barrier RoCE liveness mismatch for peer rank {r}: blocks={got_blocks} (want {agreed}), rank={got_rank}, magic={got_magic:#x}"
                        ),
                    });
                }
            }
        }
        agreed
    } else {
        local_num_blocks
    };
    if num_blocks < 8 {
        return Err(EngineError::Capacity(format!(
            "insufficient unified memory after weights for paged KV pool: only {num_blocks} blocks fit inside {:.2} GiB safe budget",
            max_safe_paged_bytes as f64 / BYTES_PER_GIB
        )));
    }

    let mut kv_source_pools = Vec::with_capacity(source_layer_specs.len());
    for &(lid, _states_per_block, kv_page_bytes, idx_page_bytes) in &source_layer_specs {
        let compressed_kv_base = owned.alloc_zeroed(num_blocks * kv_page_bytes)?;
        let indexer_k_base = owned.alloc_zeroed(num_blocks * idx_page_bytes)?;
        if let Some(ref mut comp) = layers[lid].compressor {
            comp.compressed_kv_cache = compressed_kv_base;
        }
        if let Some(ref mut idx) = layers[lid].indexer {
            idx.k_cache_fp8 = indexer_k_base;
        }
        kv_source_pools.push(KvSourcePoolInfo {
            compressed_kv_base,
            indexer_k_base,
            kv_page_bytes,
            idx_page_bytes,
        });
    }

    Ok((num_blocks, total_mem_now, kv_source_pools))
}

#[allow(clippy::too_many_arguments)]
fn build_step_bridge(
    owned: OwnedGpuMemory,
    model_cfg: &ModelConfig,
    engine_cfg: &EngineConfig,
    arena: ScratchArena,
    graph_ops: &RealCudaGraphOps,
    swa_cache_slab: DevicePtr,
    swa_page_stride: usize,
    swa_slab_slot_bytes: usize,
    swa_cache_pages: usize,
    exl3_main: Arc<dsv4_exl3::CudaExl3Kernels>,
    lm_head: crate::weights::LinearWeight,
    comm: Arc<dyn CommBackend>,
    roce_comm: Option<Arc<RoceOneshotComm>>,
    tp_size: usize,
    tp_rank: usize,
    local_vocab: usize,
    num_blocks: usize,
    swa_ring_pages_per_seq: usize,
    swa_ring_tokens_per_seq: usize,
    swa_caches: Vec<DevicePtr>,
    kv_source_pools: Vec<KvSourcePoolInfo>,
    markov_embed_host: Vec<u16>,
    markov_head_dev: DevicePtr,
    max_rows: usize,
    profile_timing: bool,
) -> Result<Arc<GpuStepBridge>> {
    let max_blocks_per_seq = engine_cfg.max_model_len.div_ceil(SWA_PAGE_TOKENS);
    let control_slab = PinnedControlSlab::new(
        &arena,
        tp_size,
        max_blocks_per_seq,
        model_cfg.sliding_window,
    )?;
    let max_reqs_arena = arena.dims.max_reqs;
    let step_profiler = if profile_timing {
        Some(Mutex::new(StepTimingProfiler::new()?))
    } else {
        None
    };
    let swa_copy_stream = CudaStream::create()?;
    let swa_cap_ready_event = match CudaEvent::create() {
        Ok(ev) => ev,
        Err(err) => {
            let _ = swa_copy_stream.destroy();
            return Err(err);
        }
    };
    let mut swa_slot_events = Vec::with_capacity(swa_cache_pages);
    for _ in 0..swa_cache_pages {
        match CudaEvent::create() {
            Ok(ev) => swa_slot_events.push(ev),
            Err(err) => {
                for ev in swa_slot_events {
                    let _ = ev.destroy();
                }
                let _ = swa_cap_ready_event.destroy();
                let _ = swa_copy_stream.destroy();
                return Err(err);
            }
        }
    }
    let total_swa_ring_pages = engine_cfg
        .max_num_seqs
        .saturating_mul(swa_ring_pages_per_seq);
    let c128_bt_stride = (max_blocks_per_seq / 2).max(1);
    let c128_bt_pinned = Some(PinnedBuffer::alloc(
        max_reqs_arena * c128_bt_stride * DType::I32.byte_size(),
    )?);
    let c128_dense_lens_pinned = Some(PinnedBuffer::alloc(
        max_rows * DType::I32.byte_size(),
    )?);
    Ok(Arc::new(GpuStepBridge {
        _owned_mem: owned,
        model_cfg: model_cfg.clone(),
        arena,
        main_stream: graph_ops.main_stream(),
        swa_copy_stream,
        swa_cap_ready_event,
        swa_cache_slab,
        swa_page_stride,
        swa_slab_slot_bytes,
        exl3_main,
        lm_head,
        comm,
        roce_comm,
        tp_size,
        tp_rank,
        vocab_size: model_cfg.vocab_size,
        local_vocab,
        kv_num_blocks: num_blocks,
        max_blocks_per_seq,
        swa_ring_pages_per_seq,
        swa_ring_tokens_per_seq,
        swa_caches,
        kv_source_pools,
        markov_embed_host,
        markov_head_dev,
        staging: Mutex::new(HostStagingScratch {
            slab: control_slab,
            gpu_swa_bt_slot: vec![usize::MAX; max_reqs_arena],
            gpu_swa_bt_valid: vec![0; max_reqs_arena],
            gpu_cmp_bt: (0..max_reqs_arena).map(|_| Vec::new()).collect(),
            logits_bf16_readback: Vec::new(),
            swa_cache: SwaPageCache::new(
                swa_slot_events,
                total_swa_ring_pages,
                swa_ring_pages_per_seq,
            ),
            c128_bt_pinned,
            c128_dense_lens_pinned,
            c128_bt_stride,
        }),
        profiler: step_profiler,
    }))
}
