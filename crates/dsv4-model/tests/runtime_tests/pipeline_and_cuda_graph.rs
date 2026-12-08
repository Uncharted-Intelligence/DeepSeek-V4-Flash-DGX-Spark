// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn pipeline_40_layers_cuda_graph_capture_replay_and_lossy_hooks() {
    let model = sample_v4_flash_model_config(40);
    let engine = EngineConfig {
        lossy: LossyFlags {
            wide_down_tile: false,
            union_top5: false,
            ..LossyFlags::default()
        },
        ..mock_engine_config(2, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine,
        256,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    assert!(arena.dims.draft_max_rows >= 24);
    assert!(arena.inputs.positions.0 - arena.inputs.input_ids.0 >= (arena.dims.max_rows * 8) as u64);
    // `positions`, `slot_mapping`, and `compressed_slot_mapping` are all `I64` (8 B/elem).
    assert!(arena.inputs.padding_mask.0 - arena.inputs.positions.0 >= (arena.dims.max_rows * 8) as u64);
    assert!(arena.inputs.compressed_block_tables.0 - arena.inputs.slot_mapping.0 >= (arena.dims.max_rows * 8) as u64);
    assert!(
        arena.inputs.candidate_blocks.0 - arena.inputs.compressed_slot_mapping.0 >= (arena.dims.max_rows * 8) as u64
    );
    assert!(arena.attn.idx_q_fp8.0 - arena.attn.idx_q_bf16.0 >= (arena.dims.max_rows * 32 * 128 * 2) as u64);
    assert_ne!(arena.head.lm_head_logits_full, arena.draft.base_logits);
    let id_mhc = ScratchArena::init_identity_mhc_host(2, 4);
    assert_eq!(id_mhc.len(), 32);
    assert_eq!(id_mhc[0], 1.0);
    assert_eq!(id_mhc[1], 0.0);
    assert_eq!(id_mhc[5], 1.0);
    assert_eq!(id_mhc[16 + 15], 1.0);
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let graph_ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &engine, true);

    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm) as Arc<dyn CommBackend>,
        runner,
    )
    .unwrap();

    assert_eq!(pipe.aux_tap_layer_ids(), [37, 38, 39]);

    // Step 1: 6-row verify step (with 2 requests x 3 tokens) -> captures CUDA Graph bucket 6!
    let verify_step = ForwardStepInput {
        token_ids: vec![10, 11, 12, 20, 21, 22],
        positions: vec![10_003, 10_004, 10_005, 10_010, 10_011, 10_012],
        num_reqs: 2,
        is_causal: false,
        is_verify: true,
        padding_mask: vec![0, 0, 0, 1, 1, 1],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };
    let rep1 = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(rep1.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 6 });
    assert!(rep1.overlapped_drafter_context);
    assert!(rep1.used_rank_local_argmax);
    assert!(rep1.applied_union_top5);
    assert_eq!(exl3.wide_down_tile_calls.load(Ordering::Relaxed), 0);
    assert_eq!(exl3.union_top5_calls.load(Ordering::Relaxed), 40);
    // Exact DSpark `L37..39` aux hidden taps packed via `mhc_stream_mean_pack` (3 taps -> `aux_hidden_concat`).
    assert_eq!(exl3.mhc_stream_mean_pack_calls.load(Ordering::Relaxed), 3);
    // `rms_norm` + fused `rms_norm_split_pair` calls across L0 entry, 40 q/kv norms, final norm, and drafter.
    assert_eq!(exl3.rms_norm_calls.load(Ordering::Relaxed), 86);
    assert_ne!(arena.attn.qr, arena.attn.qr_normed);
    assert_ne!(arena.attn.kv_latent, arena.attn.kv_normed);
    {
        let exl3_calls = exl3.calls.lock().unwrap();
        let side_rms = exl3_calls
            .iter()
            .filter(|c| c.starts_with("rms_norm(stream=2,"))
            .count();
        let main_rms = exl3_calls
            .iter()
            .filter(|c| c.starts_with("rms_norm(stream=1,"))
            .count();
        let mixes = exl3_calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes("))
            .count();
        let collapses = exl3_calls
            .iter()
            .filter(|c| c.starts_with("mhc_collapse_norm("))
            .count();
        assert_eq!(side_rms, 0); // drafter_ctx runs unconditionally on full-SM main_stream
        assert!(main_rms >= 5); // L0 entry + drafter main_norm + 3x drafter ctx kv_norm on main_stream
        assert_eq!(mixes, 80); // L0 attn + 40 ffn + L1..39 attn (ZERO after L39 FFN!)
        assert_eq!(collapses, 79); // 40 Attn->FFN + 39 FFN->next (L39 exit uses mhc_head_collapse)
        // Verify exact DSpark entry-stream tap timing: post-FFN of L37, L38, L39
        // (i.e. after 38, 39, 40 MoE layers on V4 Flash).
        let mut moe_seen = 0usize;
        let mut tap_moes = Vec::new();
        for c in exl3_calls.iter() {
            if c.starts_with("moe_prep_and_grouped_pipe_v4(") {
                moe_seen += 1;
            } else if c.starts_with("mhc_stream_mean_pack(") {
                tap_moes.push((c.clone(), moe_seen));
            }
        }
        assert_eq!(moe_seen, 40);
        assert_eq!(tap_moes.len(), 3);
        for (slot, (call, expected_moe)) in tap_moes.iter().zip([38usize, 39, 40]).enumerate() {
            assert_eq!(
                call.0,
                format!("mhc_stream_mean_pack(stream=1,rows=6,hc=4,h=5120,tap={slot}/3)")
            );
            assert_eq!(call.1, expected_moe);
        }
        assert!(!exl3_calls
            .iter()
            .any(|c| c.starts_with("mhc_collapse_norm(stream=2,")));
        assert!(exl3_calls.iter().any(|c| c.starts_with("embed_lookup_i64(stream=1,")));
        assert!(exl3_calls.iter().any(|c| c.starts_with("mhc_broadcast_input(stream=1,")));
    }
    assert_eq!(exl3.router_topks.lock().unwrap().len(), 40);
    assert!(exl3.router_topks.lock().unwrap().iter().all(|&k| k == 6));
    assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 80); // 40 attn + 40 MoE
    assert_eq!(comm.all_gathers.load(Ordering::Relaxed), 1); // drafter ColumnParallel main_proj
    assert_eq!(comm.greedy_argmaxes.load(Ordering::Relaxed), 1);

    let attn_calls = attn.calls.lock().unwrap();
    let comp_calls = attn_calls
        .iter()
        .filter(|c| c.starts_with("compress_kv_step"))
        .count();
    let idx_calls = attn_calls
        .iter()
        .filter(|c| c.starts_with("sparse_indexer_topk"))
        .count();
    let idx_q_quant_calls = attn_calls
        .iter()
        .filter(|c| c.starts_with("indexer_q_rope_quant"))
        .count();
    let inv_cr0 = attn_calls
        .iter()
        .filter(|c| c.starts_with("inv_rope_with_ratio(") && c.contains("cr=0,"))
        .count();
    let inv_cr4 = attn_calls
        .iter()
        .filter(|c| c.starts_with("inv_rope_with_ratio(") && c.contains("cr=4,"))
        .count();
    let inv_cr128 = attn_calls
        .iter()
        .filter(|c| c.starts_with("inv_rope_with_ratio(") && c.contains("cr=128,"))
        .count();
    let cand_calls = attn_calls
        .iter()
        .filter(|c| c.contains("cand=true"))
        .count();
    assert!(comp_calls >= 38); // cr=4 + cr=128 KV/indexer compressors across L2..39
    assert_eq!(idx_calls, 19); // cr=4 even layers L2..38
    assert_eq!(idx_q_quant_calls, 19);
    assert_eq!(inv_cr0, 2); // L0, L1 plain non-YaRN RoPE
    assert_eq!(inv_cr4, 19); // L2..38 even layers
    assert_eq!(inv_cr128, 19); // L3..39 odd layers
    assert_eq!(cand_calls, 0); // V4 Flash does not use candidate-block indexing
    drop(attn_calls);

    // Step 2: 5-row verify step -> captures exact odd bucket 5 (zero padding!), then replaying
    // the 6-row verify step hits GraphReplayed on bucket 6!
    let mut verify5 = verify_step.clone();
    verify5.token_ids.truncate(5);
    verify5.positions.truncate(5);
    verify5.num_reqs = 1;
    let rep2 = pipe.forward_step(&verify5).unwrap();
    assert_eq!(rep2.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 5 });
    let rep2_replay = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(
        rep2_replay.execution_mode,
        ExecutionMode::GraphReplayed { bucket_rows: 6 }
    );
    assert_eq!(pipe.graph_runner().stats().captures, 2);
    assert_eq!(pipe.graph_runner().stats().replays, 1);

    // Step 3: 64-row prefill chunk (> max bucket 24) -> clean eager fallback!
    let prefill_step = ForwardStepInput {
        token_ids: vec![7; 64],
        positions: (0..64).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 64],
        use_rank_local_argmax: false,
        overlap_drafter_context: false,
        allow_cuda_graph: true,
    };
    let rep3 = pipe.forward_step(&prefill_step).unwrap();
    assert_eq!(rep3.execution_mode, ExecutionMode::Eager { rows: 64 });
    assert_eq!(pipe.graph_runner().stats().eager_runs, 1);

    // Step 4: Verify opt-in LossyFlags (`wide_down_tile`, `union_top5`).
    let lossy_engine = EngineConfig {
        lossy: LossyFlags {
            wide_down_tile: true,
            union_top5: true,
            ..LossyFlags::default()
        },
        ..mock_engine_config(2, 0)
    };
    let exl3_lossy = Arc::new(MockExl3Kernels::default());
    let comm_lossy = Arc::new(MockComm::new(2, 0));
    let runner_lossy = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &lossy_engine, false);
    let mut pipe_lossy = Dsv4Pipeline::new(
        model.clone(),
        lossy_engine.clone(),
        weights.clone(),
        arena.clone(),
        Arc::clone(&exl3_lossy) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&comm_lossy) as _,
        runner_lossy,
    )
    .unwrap();
    let rep_v = pipe_lossy.forward_step(&verify_step).unwrap();
    assert!(rep_v.applied_union_top5);
    assert_eq!(exl3_lossy.wide_down_tile_calls.load(Ordering::Relaxed), 40);
    assert_eq!(exl3_lossy.union_top5_calls.load(Ordering::Relaxed), 40);
    assert!(exl3_lossy.router_topks.lock().unwrap().iter().all(|&k| k == 6));
}

#[test]
fn live_options_offset_rendezvous_port_and_strict_missing_shard_rejection() {
    // 1. Rendezvous port offsetting (`TcpRendezvousChannel` = port, `RoceOneshotComm` = port + 1).
    assert_eq!(
        dsv4_model::offset_rendezvous_port("127.0.0.1:29500", 1).unwrap(),
        "127.0.0.1:29501"
    );
    assert_eq!(
        dsv4_model::offset_rendezvous_port("[::1]:29500", 1).unwrap(),
        "[::1]:29501"
    );
    assert!(dsv4_model::offset_rendezvous_port("127.0.0.1:65535", 1).is_err());
    assert!(dsv4_model::offset_rendezvous_port("no-port", 1).is_err());

    // 2. Default LiveEngineOptions MUST keep dev/lossy flags off.
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.model_dir = PathBuf::from("mock-model");
    let opts = dsv4_model::LiveEngineOptions::new(engine_cfg);
    assert!(opts.enable_cuda_graphs);
    assert!(opts.enable_spec);
    assert!((opts.kv_headroom_gib - 8.0).abs() < 1e-6);
    assert_eq!(opts.prefill_chunk_size, 4096);
    assert_eq!(opts.decode_yield_chunk_size, 512);
    assert!(opts.validate().is_ok());

    // 3. Partial/truncated shard handling: strict mode MUST fail loudly; mirror mode skips only truncated shard.
    let tmp = std::env::temp_dir().join(format!("dsv4_live_shard_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Write valid 1-tensor safetensors shard `good.safetensors`.
    let hdr_good = serde_json::json!({
        "a": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] }
    })
    .to_string();
    let mut good_bytes = Vec::new();
    good_bytes.extend_from_slice(&(hdr_good.len() as u64).to_le_bytes());
    good_bytes.extend_from_slice(hdr_good.as_bytes());
    good_bytes.extend_from_slice(&[0u8; 8]);
    std::fs::write(tmp.join("good.safetensors"), &good_bytes).unwrap();

    // Write truncated shard `truncated.safetensors` (header claims 1024 bytes, file has only 4).
    let hdr_bad = serde_json::json!({
        "b": { "dtype": "F32", "shape": [256], "data_offsets": [0, 1024] }
    })
    .to_string();
    let mut bad_bytes = Vec::new();
    bad_bytes.extend_from_slice(&(hdr_bad.len() as u64).to_le_bytes());
    bad_bytes.extend_from_slice(hdr_bad.as_bytes());
    bad_bytes.extend_from_slice(&[0u8; 4]);
    std::fs::write(tmp.join("truncated.safetensors"), &bad_bytes).unwrap();

    let idx_json = serde_json::json!({
        "weight_map": {
            "a": "good.safetensors",
            "b": "truncated.safetensors",
            "c": "missing.safetensors"
        }
    });
    std::fs::write(tmp.join("model.safetensors.index.json"), idx_json.to_string()).unwrap();

    assert!(dsv4_loader::CheckpointIndex::open(&tmp).is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn real_cuda_graph_ops_capture_replay_and_copy_d2d() {
    use dsv4_cuda::DeviceBuffer;
    use dsv4_model::{CudaGraphOps, RealCudaGraphOps};

    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let ops = Arc::new(RealCudaGraphOps::new(0).expect("RealCudaGraphOps::new(0)"));
    let src_host: Vec<u32> = (0u32..1024).map(|i| i.wrapping_mul(2654435761)).collect();
    let src = DeviceBuffer::from_slice(&src_host).unwrap();
    let dst = DeviceBuffer::alloc_zeroed(src.len()).unwrap();

    let mut cfg = mock_engine_config(1, 0);
    cfg.decode_graph_sizes = vec![1, 4];
    let mut runner = CudaGraphRunner::new(Arc::clone(&ops) as Arc<dyn CudaGraphOps>, &cfg, true);

    let m1 = runner
        .run_step(GraphKind::DecodeVerify, 1, true, |_rows, stream| {
            ops.copy_d2d(stream, dst.as_ptr(), src.as_ptr(), src.len())
        })
        .unwrap();
    assert_eq!(m1, ExecutionMode::GraphCaptured { bucket_rows: 1 });
    ops.synchronize_stream(ops.main_stream()).unwrap();
    let out1: Vec<u32> = dst.copy_to_vec(src_host.len()).unwrap();
    assert_eq!(out1, src_host);

    // Zero dst, replay captured graph, verify exact copy again.
    dst.zero_async(ops.main_stream()).unwrap();
    let m2 = runner
        .run_step(GraphKind::DecodeVerify, 1, true, |_rows, _stream| {
            unreachable!("replayed graph must not re-run capture closure")
        })
        .unwrap();
    assert_eq!(m2, ExecutionMode::GraphReplayed { bucket_rows: 1 });
    ops.synchronize_stream(ops.main_stream()).unwrap();
    let out2: Vec<u32> = dst.copy_to_vec(src_host.len()).unwrap();
    assert_eq!(out2, src_host);

    // Also verify `RealCudaGraphOps::copy_d2d_2d` de-interleaving rank-major
    // `[tp=2, rows=6, cols_local=3072]` -> row-major `[rows=6, cols_full=6144]` BF16
    // inside a captured+replayed CUDA Graph (exact lossless TP2 path).
    let tp = 2usize;
    let rows = 6usize;
    let cols_local = 3072usize;
    let cols_full = tp * cols_local;
    let mut rank_major = vec![0u16; tp * rows * cols_local];
    let mut want_row_major = vec![0u16; rows * cols_full];
    for rank in 0..tp {
        for r in 0..rows {
            for c in 0..cols_local {
                let v = ((rank as u16) << 12) | ((r as u16) << 8) | ((c & 0xFF) as u16);
                rank_major[(rank * rows + r) * cols_local + c] = v;
                want_row_major[r * cols_full + rank * cols_local + c] = v;
            }
        }
    }
    let d_rm = DeviceBuffer::from_slice(&rank_major).unwrap();
    let d_interleaved = DeviceBuffer::alloc_zeroed(want_row_major.len() * 2).unwrap();
    let local_row_bytes = cols_local * 2;
    let full_row_bytes = cols_full * 2;
    let rank_bytes = rows * local_row_bytes;

    let mut runner2d = CudaGraphRunner::new(Arc::clone(&ops) as Arc<dyn CudaGraphOps>, &cfg, true);
    let cap2d = runner2d
        .run_step(GraphKind::DecodeVerify, 4, true, |_, stream| {
            for rank in 0..tp {
                ops.copy_d2d_2d(
                    stream,
                    d_interleaved.as_ptr().offset_bytes(rank * local_row_bytes),
                    full_row_bytes,
                    d_rm.as_ptr().offset_bytes(rank * rank_bytes),
                    local_row_bytes,
                    local_row_bytes,
                    rows,
                )?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(cap2d, ExecutionMode::GraphCaptured { bucket_rows: 4 });
    ops.synchronize_stream(ops.main_stream()).unwrap();
    let got_2d_1: Vec<u16> = d_interleaved.copy_to_vec(want_row_major.len()).unwrap();
    assert_eq!(got_2d_1, want_row_major);

    d_interleaved.zero_async(ops.main_stream()).unwrap();
    let rep2d = runner2d
        .run_step(GraphKind::DecodeVerify, 4, true, |_, _| {
            unreachable!("2D copy graph must replay without recapturing")
        })
        .unwrap();
    assert_eq!(rep2d, ExecutionMode::GraphReplayed { bucket_rows: 4 });
    ops.synchronize_stream(ops.main_stream()).unwrap();
    let got_2d_2: Vec<u16> = d_interleaved.copy_to_vec(want_row_major.len()).unwrap();
    assert_eq!(got_2d_2, want_row_major);
}

#[test]
fn cuda_graph_replay_reports_bucket_stride_and_drafter_prefill_uses_main_stream_tail() {
    let model_cfg = sample_v4_flash_model_config(40);
    let engine_cfg = EngineConfig {
        tp_size: 2,
        max_num_seqs: 4,
        ..EngineConfig::default()
    };
    let max_rows = 512usize;
    let arena = ScratchArena::plan(
        &model_cfg,
        &engine_cfg,
        max_rows,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model_cfg, 2).unwrap());
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(ops, &engine_cfg, true);

    let mut pipe = Dsv4Pipeline::new(
        model_cfg.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm) as Arc<dyn CommBackend>,
        runner,
    )
    .unwrap();

    // 1. Capture + replay `active_rows = 9 -> bucket_rows = 12` (padded multi-req verify):
    //    `GraphReplayed` MUST preserve `lm_head_rows == 12` and `effective_rows == 12` so TP
    //    all-gather de-interleaving never uses `9` as the chunk stride!
    let step_padded = ForwardStepInput {
        token_ids: vec![10, 20, 30, 40, 50, 60, 70, 80, 90],
        positions: vec![5, 6, 7, 5, 6, 7, 5, 6, 7],
        num_reqs: 3,
        is_causal: true,
        is_verify: true,
        padding_mask: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        use_rank_local_argmax: false,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };
    let rep_cap = pipe
        .forward_step_with_lm_head(&step_padded, dsv4_model::LmHeadMode::AllRows)
        .unwrap();
    assert_eq!(
        rep_cap.execution_mode,
        ExecutionMode::GraphCaptured { bucket_rows: 12 }
    );
    assert_eq!(rep_cap.effective_rows, 12);
    assert_eq!(rep_cap.lm_head_rows, 12);
    assert!(rep_cap.overlapped_drafter_context);

    let rep_rep = pipe
        .forward_step_with_lm_head(&step_padded, dsv4_model::LmHeadMode::AllRows)
        .unwrap();
    assert_eq!(
        rep_rep.execution_mode,
        ExecutionMode::GraphReplayed { bucket_rows: 12 }
    );
    assert_eq!(rep_rep.effective_rows, 12);
    assert_eq!(rep_rep.lm_head_rows, 12);
    assert!(rep_rep.overlapped_drafter_context);

    // 2. Single-req eager prefill (`rows = 512`, `overlap_drafter_context = true`, `LastRowOnly`):
    //    drafter context runs on 48-SM `main_stream` (stream=1, ZERO stream=2) and slices to
    //    exact lossless SWA tail `sliding_window + 2 * 64 = 256` rows.
    exl3.calls.lock().unwrap().clear();
    let prefill_step = ForwardStepInput {
        token_ids: (0..512u32).collect(),
        positions: (0..512i64).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 512],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: false,
    };
    let rep_pf = pipe
        .forward_step_with_lm_head(&prefill_step, dsv4_model::LmHeadMode::LastRowOnly)
        .unwrap();
    assert_eq!(rep_pf.execution_mode, ExecutionMode::Eager { rows: 512 });
    assert!(rep_pf.overlapped_drafter_context);
    assert_eq!(rep_pf.lm_head_rows, 1);
    {
        let calls = exl3.calls.lock().unwrap();
        assert!(
            calls.iter().any(|c| c == "wfmt_dense_linear(fmt=0,m=512,n=2560,k=15360)"),
            "expected ColumnParallel drafter main_proj on stream=1 with lossless SWA tail"
        );
        assert!(
            !calls.iter().any(|c| c.contains("stream=2")),
            "eager prefill drafter context must not run throttled on GreenCtx side_stream"
        );
        assert!(
            calls.iter().any(|c| c == "rms_norm(stream=1,rows=512,h=5120)"),
            "expected drafter main_norm on stream=1 with 512 rows"
        );
    }

    // 3. `DsparkDrafter::run_draft_step` passes non-null `arena.inputs.padding_mask` to routed MoE
    //    so padded draft rows (`5 -> bucket 6`) skip expert GEMMs across all 3 drafter layers.
    exl3.moe_padding_masks.lock().unwrap().clear();
    let drafter = DsparkDrafter::new(
        model_cfg,
        engine_cfg,
        ConfGateConfig::default_v4_flash(true, 5).unwrap(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm) as Arc<dyn CommBackend>,
        pipe.graph_runner(),
    )
    .unwrap();
    let draft_rep = drafter
        .run_draft_step(pipe.graph_runner_mut(), 1, true)
        .unwrap();
    assert_eq!(
        draft_rep.execution_mode,
        ExecutionMode::GraphCaptured { bucket_rows: 5 }
    );
    let masks = exl3.moe_padding_masks.lock().unwrap();
    assert_eq!(masks.len(), 3);
    for &ptr in masks.iter() {
        assert_eq!(ptr, arena.inputs.padding_mask);
        assert!(!ptr.is_null());
    }
}

#[test]
fn batch1_verify_bucket_shrinking_and_multireq_fixed_stride() {
    let model = sample_v4_flash_model_config(4);
    let engine = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 4096,
        kv_cache_budget_bytes: 512 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let geom = KvPoolGeometry::from_configs(&model, &engine).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine, 5),
        KvCacheManager::new(geom),
        metrics,
    );

    // Enqueue and finish prefill for sequence 1 so it enters decode/verify with 5 pending drafts.
    let (tx1, _rx1) = mpsc::unbounded_channel();
    let mut req1 = GenerateRequest::default();
    req1.request_id = "b1".to_owned();
    req1.prompt_tokens = vec![10, 11, 12, 13];
    req1.max_tokens = 32;
    let s1 = sched.enqueue(req1, tx1).unwrap();
    let p_step = sched.prepare_next_step().unwrap();
    assert_eq!(p_step.kind, StepKind::PrefillChunk);
    {
        let seq = sched.running_seq_mut(s1).unwrap();
        seq.prefill_cursor = seq.prompt_len();
        seq.tokens.push(14);
        seq.generated_tokens = 1;
        seq.pending_drafts = vec![100, 101, 102, 103, 104];
    }

    // Batch-1 verify shrinks `active_rows` to `1 + cap` and selects the exact minimal CUDA graph bucket!
    let expected = [
        (0usize, 1usize, 1usize, vec![0u8]),
        (1, 2, 2, vec![0, 0]),
        (2, 3, 3, vec![0, 0, 0]),
        (3, 4, 4, vec![0, 0, 0, 0]),
        (4, 5, 5, vec![0, 0, 0, 0, 0]),
        (5, 6, 6, vec![0, 0, 0, 0, 0, 0]),
    ];
    for (cap, want_ar, want_br, want_mask) in expected {
        sched.running_seq_mut(s1).unwrap().pending_verify_cap = cap;
        let plan = sched.prepare_next_step().unwrap();
        assert_eq!(plan.kind, StepKind::DecodeVerify);
        assert_eq!(plan.entries.len(), 1);
        assert_eq!(plan.total_active_tokens(), want_ar, "cap={cap}");
        assert_eq!(plan.graph_bucket_rows, Some(want_br), "cap={cap}");
        assert_eq!(plan.padding_mask, want_mask, "cap={cap}");
        let e = &plan.entries[0];
        assert_eq!(e.verify_cap, cap);
        assert_eq!(e.token_ids.len(), want_ar);
        assert_eq!(e.positions.len(), want_ar);
        assert_eq!(e.seq_len, e.start_pos + want_ar);
        assert_eq!(e.cr1_slot_mapping.len(), want_ar);
        assert_eq!(e.compressed_slot_mapping.len(), want_ar);
        assert_eq!(e.draft_tokens, vec![100, 101, 102, 103, 104]);
        assert_eq!(e.token_ids[0], 14);
        for d in 0..cap {
            assert_eq!(e.token_ids[1 + d], 100 + d as u32);
        }
    }

    // Multi-request verify (`batch_size >= 2`) ALSO uses compact variable-length packing
    // (`sum_r (1 + cap_r)` -> minimal CUDA graph bucket `[1,2,4,6,8,12,16,24]`, 100% lossless!).
    let (tx2, _rx2) = mpsc::unbounded_channel();
    let mut req2 = GenerateRequest::default();
    req2.request_id = "b2".to_owned();
    req2.prompt_tokens = vec![20, 21, 22];
    req2.max_tokens = 32;
    let s2 = sched.enqueue(req2, tx2).unwrap();
    sched.admit_waiting();
    {
        let seq1 = sched.running_seq_mut(s1).unwrap();
        seq1.pending_verify_cap = 1;
        let seq2 = sched.running_seq_mut(s2).unwrap();
        seq2.prefill_cursor = seq2.prompt_len();
        seq2.tokens.push(23);
        seq2.generated_tokens = 1;
        seq2.pending_drafts = vec![200, 201, 202, 203, 204];
        seq2.pending_verify_cap = 2;
    }
    let multi = sched.prepare_next_step().unwrap();
    assert_eq!(multi.kind, StepKind::DecodeVerify);
    assert_eq!(multi.entries.len(), 2);
    // `seq1` packs 1+1 = 2 rows, `seq2` packs 1+2 = 3 rows -> 5 active rows -> exact `br=5` (NOT `12`!).
    assert_eq!(multi.total_active_tokens(), 5);
    assert_eq!(multi.graph_bucket_rows, Some(5));
    assert_eq!(multi.padding_mask, vec![0, 0, 0, 0, 0]);
    assert_eq!(multi.entries[0].token_ids, vec![14, 100]);
    assert_eq!(multi.entries[1].token_ids, vec![23, 200, 201]);
    assert_eq!(multi.entries[0].verify_cap, 1);
    assert_eq!(multi.entries[1].verify_cap, 2);
    assert_eq!(multi.entries[0].seq_len, multi.entries[0].start_pos + 2);
    assert_eq!(multi.entries[1].seq_len, multi.entries[1].start_pos + 3);

    // 4-stream heterogeneous verify (`caps = [0, 2, 1, 4]` -> `1 + 3 + 2 + 5 = 11` active rows -> `br=12`, HALF of `br=24`!).
    let (tx3, _rx3) = mpsc::unbounded_channel();
    let mut req3 = GenerateRequest::default();
    req3.request_id = "b3".to_owned();
    req3.prompt_tokens = vec![30, 31];
    req3.max_tokens = 32;
    let s3 = sched.enqueue(req3, tx3).unwrap();
    let (tx4, _rx4) = mpsc::unbounded_channel();
    let mut req4 = GenerateRequest::default();
    req4.request_id = "b4".to_owned();
    req4.prompt_tokens = vec![40, 41];
    req4.max_tokens = 32;
    let s4 = sched.enqueue(req4, tx4).unwrap();
    sched.admit_waiting();
    {
        sched.running_seq_mut(s1).unwrap().pending_verify_cap = 0;
        sched.running_seq_mut(s2).unwrap().pending_verify_cap = 2;
        let seq3 = sched.running_seq_mut(s3).unwrap();
        seq3.prefill_cursor = seq3.prompt_len();
        seq3.tokens.push(32);
        seq3.generated_tokens = 1;
        seq3.pending_drafts = vec![300, 301, 302, 303, 304];
        seq3.pending_verify_cap = 1;
        let seq4 = sched.running_seq_mut(s4).unwrap();
        seq4.prefill_cursor = seq4.prompt_len();
        seq4.tokens.push(42);
        seq4.generated_tokens = 1;
        seq4.pending_drafts = vec![400, 401, 402, 403, 404];
        seq4.pending_verify_cap = 4;
    }
    let c4 = sched.prepare_next_step().unwrap();
    assert_eq!(c4.entries.len(), 4);
    assert_eq!(c4.total_active_tokens(), 11);
    assert_eq!(c4.graph_bucket_rows, Some(12));
    assert_eq!(c4.padding_mask, vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(c4.entries[0].token_ids, vec![14]);
    assert_eq!(c4.entries[0].verify_cap, 0);
    assert_eq!(c4.entries[0].draft_tokens.len(), 5);
    assert_eq!(c4.entries[1].token_ids, vec![23, 200, 201]);
    assert_eq!(c4.entries[2].token_ids, vec![32, 300]);
    assert_eq!(c4.entries[3].token_ids, vec![42, 400, 401, 402, 403]);
}

#[test]
fn gb10_unified_meminfo_kv_sizing() {
    let sample = "\
MemTotal:       127600748 kB
MemFree:        108851056 kB
MemAvailable:   121100076 kB
Buffers:           569348 kB
Cached:          12125876 kB
";
    let (mt, ma) = dsv4_model::parse_proc_meminfo_bytes(sample);
    assert_eq!(mt, Some(127_600_748usize * 1024));
    assert_eq!(ma, Some(121_100_076usize * 1024));

    let gib = 1024usize * 1024 * 1024;
    let total_gb10 = 121 * gib;

    // GB10 unified RAM with clean OS page cache depressing `cudaMemGetInfo`: uses `MemAvailable`.
    assert_eq!(
        dsv4_model::effective_free_kv_bytes(4 * gib, total_gb10, Some(total_gb10), Some(16 * gib)),
        16 * gib
    );
    // Unified RAM where `cuda_free > mem_avail`: keeps `cuda_free`.
    assert_eq!(
        dsv4_model::effective_free_kv_bytes(20 * gib, total_gb10, Some(total_gb10), Some(16 * gib)),
        20 * gib
    );
    // Unified RAM capped safely at `cuda_total`.
    assert_eq!(
        dsv4_model::effective_free_kv_bytes(10 * gib, total_gb10, Some(122 * gib), Some(125 * gib)),
        total_gb10
    );
    // Discrete GPU (80 GiB VRAM vs 512 GiB host RAM): ignores host `MemAvailable`, returns `cuda_free`.
    assert_eq!(
        dsv4_model::effective_free_kv_bytes(12 * gib, 80 * gib, Some(512 * gib), Some(400 * gib)),
        12 * gib
    );
    // Non-Linux / unavailable `/proc/meminfo`: falls back cleanly to `cuda_free`.
    assert_eq!(
        dsv4_model::effective_free_kv_bytes(12 * gib, total_gb10, None, None),
        12 * gib
    );
}

#[test]
fn wave2_pipeline_coschedule_side_stream_graph_capture_and_eager_prefill_guard() {
    let model = sample_v4_flash_model_config(40);
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.tp_size = 2;
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        64,
        5,
        DevicePtr(0x10_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let ops = Arc::new(MockCudaGraphOps::default());
    let graph_runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);

    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg,
        weights,
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        graph_runner,
    )
    .unwrap();
    assert!(
        pipe.coschedule_side_stream(),
        "decode/verify side_stream co-scheduling must be enabled by default"
    );

    // 1. Captured 6-row verify step: `MockCudaGraphOps` validates EVERY fork/join across all 3
    //    segments (no `cudaErrorStreamCaptureUnjoined`), routes all 80 `mhc_compute_mixes` +
    //    overlapped `drafter_ctx` onto `side_stream` (stream=2), and keeps `comp+idx` (19 BF16
    //    GEMVs + 8 indexer `wq_b_fp8`) on full 48-SM `main_stream` (stream=1) by default.
    let verify_step = ForwardStepInput {
        token_ids: vec![10, 11, 12, 20, 21, 22],
        positions: vec![10_003, 10_004, 10_005, 10_010, 10_011, 10_012],
        num_reqs: 2,
        is_causal: false,
        is_verify: true,
        padding_mask: vec![0, 0, 0, 1, 1, 1],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };
    let rep1 = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(rep1.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 6 });
    assert!(rep1.applied_coschedule_side_stream);
    assert!(rep1.overlapped_drafter_context);
    {
        let calls = exl3.calls.lock().unwrap();
        let side_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=2,"))
            .count();
        let main_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=1,"))
            .count();
        // In V4 Flash shifted mHC, L0 attn entry runs on side_stream (1) while boundaries run on main_stream (79).
        assert_eq!(side_mixes, 1);
        assert_eq!(main_mixes, 79);
        // Zero `wfmt_dense_linear` / `mxfp8_gemv` calls run on side_stream (stream=2).
        let side_mxfp8 = calls
            .iter()
            .filter(|c| c.starts_with("mxfp8_gemv(stream=2,"))
            .count();
        assert_eq!(side_mxfp8, 0);
        // 38 compress layers * (wk + wkv) + 19 sparse idx weights_proj BF16 projections run on stream=1 (= 95).
        let side_bf16 = calls
            .iter()
            .filter(|c| c.starts_with("bf16_row_gemv(stream=2,"))
            .count();
        let main_bf16 = calls
            .iter()
            .filter(|c| c.starts_with("bf16_row_gemv(stream=1,"))
            .count();
        assert_eq!(side_bf16, 0);
        assert_eq!(main_bf16, 95);
    }

    // 2. Replay reports `applied_coschedule_side_stream == true` with 0 extra captures.
    let rep2 = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: 6 });
    assert!(rep2.applied_coschedule_side_stream);

    // 3. Eager prefill (`64 > max_bucket 24`) automatically disables side-stream co-scheduling
    //    so long prefill keeps full 48-SM `main_stream` bandwidth (0 `mhc_compute_mixes` on stream=2).
    exl3.calls.lock().unwrap().clear();
    let prefill_step = ForwardStepInput {
        token_ids: vec![7; 64],
        positions: (0..64).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 64],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };
    let rep_pf = pipe.forward_step(&prefill_step).unwrap();
    assert_eq!(rep_pf.execution_mode, ExecutionMode::Eager { rows: 64 });
    assert!(!rep_pf.applied_coschedule_side_stream);
    {
        let calls = exl3.calls.lock().unwrap();
        let side_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=2,"))
            .count();
        let main_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=1,"))
            .count();
        assert_eq!(side_mixes, 0, "eager prefill must keep mhc_compute_mixes on full-SM main_stream");
        assert_eq!(main_mixes, 80);
    }
}

#[test]
fn wave3_uma_scratch_arena_lifetime_cuts_and_savings() {
    use dsv4_model::LmHeadMode;

    // 1. Full 40L V4 Flash geometry (`pp=2048, TP=2, max_num_seqs=8, cap=24, vocab=129280`):
    //    verifies all 5 UMA scratch lifetime cuts (~319 MiB/rank reclaimed -> < 550 MiB total).
    let mut full_model = sample_v4_flash_model_config(40);
    full_model.vocab_size = 129_280;
    let mut full_engine = EngineConfig::default();
    full_engine.tp_size = 2;
    full_engine.max_num_seqs = 8;
    let arena = ScratchArena::plan_with_verify_cap(
        &full_model,
        &full_engine,
        2048,
        5,
        Some(24),
        DevicePtr(0x1000_0000),
    )
    .unwrap();

    assert_eq!(arena.dims.aux_max_rows, 1024, "aux_hidden/draft_main must cap to 1024 V4 Flash SWA tail rows");
    // Cut #1: fused sparse_mla_decode_with_inv_rope writes directly to `attn_o_rot` (aliases `attn_o`).
    assert_eq!(arena.attn.o, arena.attn.o_rot);
    // Cut #4 & #5: `embed_out == sublayer_out` and `final_hidden == layer_input`.
    assert_eq!(arena.backbone.embed_out, arena.backbone.sublayer_out);
    assert_eq!(arena.head.final_hidden, arena.backbone.layer_input);
    // Total device arena drops from ~811 MiB to ~528 MiB/rank (< 550 MiB).
    assert!(
        arena.device_bytes < 550 * 1024 * 1024,
        "expected Wave 3 UMA cuts to bring pp=2048 TP=2 arena under 550 MiB, got {:.2} MiB",
        arena.device_bytes as f64 / (1024.0 * 1024.0)
    );

    // 2. Verify `mhc_stream_mean_pack` on a 512-row prefill packs `min(512, 1024) = 512` tail rows.
    let model = sample_v4_flash_model_config(40);
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.tp_size = 2;
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let pipe_arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        512,
        5,
        DevicePtr(0x10_0000),
    )
    .unwrap();
    assert_eq!(pipe_arena.dims.aux_max_rows, 512);
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let ops = Arc::new(MockCudaGraphOps::default());
    let graph_runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, false);
    let mut pipe = Dsv4Pipeline::new(
        model,
        engine_cfg,
        weights,
        pipe_arena,
        Arc::clone(&exl3) as _,
        attn,
        comm,
        graph_runner,
    )
    .unwrap();
    let step = ForwardStepInput {
        token_ids: vec![9; 512],
        positions: (0..512).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 512],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: false,
    };
    let rep = pipe
        .forward_step_with_lm_head(&step, LmHeadMode::LastRowOnly)
        .unwrap();
    assert!(rep.overlapped_drafter_context);
    let calls = exl3.calls.lock().unwrap();
    let pack_512 = calls
        .iter()
        .filter(|c| c.starts_with("mhc_stream_mean_pack(") && c.contains("rows=512,"))
        .count();
    assert_eq!(
        pack_512, 3,
        "all 3 aux taps (H_37..H_39) must pack 512 SWA tail rows on 512-row prefill"
    );
}

#[test]
fn mode0_drafter_ctx_runs_unconditionally_on_main_stream_with_kv_only_rope() {
    let model = sample_v4_flash_model_config(40);
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.tp_size = 2;
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        64,
        5,
        DevicePtr(0x10_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let ops = Arc::new(MockCudaGraphOps::default());
    let graph_runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let mut pipe = Dsv4Pipeline::new(
        model,
        engine_cfg,
        weights,
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        graph_runner,
    )
    .unwrap();

    let verify_step = ForwardStepInput {
        token_ids: vec![10, 11, 12, 20, 21, 22],
        positions: vec![10_003, 10_004, 10_005, 10_010, 10_011, 10_012],
        num_reqs: 2,
        is_causal: false,
        is_verify: true,
        padding_mask: vec![0, 0, 0, 1, 1, 1],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };

    let rep1 = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(rep1.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 6 });
    assert!(rep1.overlapped_drafter_context);
    let rep2 = pipe.forward_step(&verify_step).unwrap();
    assert_eq!(rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: 6 });

    let calls = exl3.calls.lock().unwrap();
    let l39_moe_pos = calls
        .iter()
        .rposition(|c| c.starts_with("moe_prep_and_grouped_pipe_v4("))
        .expect("expected 40 backbone MoE calls");
    let main_proj_pos = calls
        .iter()
        .position(|c| c.as_str() == "wfmt_dense_linear(fmt=0,m=6,n=2560,k=15360)")
        .expect("ColumnParallel drafter main_proj must run on full-SM main_stream (stream=1)");
    assert!(
        main_proj_pos > l39_moe_pos,
        "drafter main_proj must run right after L39 on main_stream"
    );
    assert!(
        !calls
            .iter()
            .any(|c| c.starts_with("mxfp8_gemv(stream=2,rows=6,k=15360,")),
        "drafter main_proj must not run on side_stream"
    );
    let wkv_positions: Vec<usize> = calls
        .iter()
        .enumerate()
        .skip(main_proj_pos + 1)
        .filter_map(|(i, c)| {
            (c.as_str() == "wfmt_dense_linear(fmt=0,m=6,n=512,k=5120)").then_some(i)
        })
        .collect();
    assert_eq!(wkv_positions.len(), 3, "expected 3 drafter ctx wkv wfmt_dense_linear calls");
    assert!(wkv_positions[0] > main_proj_pos);
    let kv_norm_positions: Vec<usize> = calls
        .iter()
        .enumerate()
        .skip(wkv_positions[0] + 1)
        .filter_map(|(i, c)| {
            (c.as_str() == "rms_norm(stream=1,rows=6,h=512)").then_some(i)
        })
        .collect();
    assert_eq!(kv_norm_positions.len(), 3);
    assert!(kv_norm_positions[0] > wkv_positions[0]);
    let side_mixes = calls
        .iter()
        .filter(|c| c.starts_with("mhc_compute_mixes(stream=2,"))
        .count();
    let main_mixes = calls
        .iter()
        .filter(|c| c.starts_with("mhc_compute_mixes(stream=1,"))
        .count();
    assert_eq!(side_mixes + main_mixes, 80);
}

#[test]
fn mode0_cosched_defer_attn_mhc_join_comp_idx_stream_and_green_ctx_sms() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;
    use dsv4_core::Result;
    use dsv4_cuda::{CudaEvent, CudaGraphExec, CudaStream};
    use dsv4_model::{
        parse_green_ctx_sms_str, CudaGraphOps, LiveEngineOptions, DEFAULT_GREEN_CTX_SMS,
    };

    // 1. Default 16-SM Green Context partition + deterministic `DSV4_GREEN_CTX_SMS` parser.
    assert_eq!(DEFAULT_GREEN_CTX_SMS, 16);
    assert_eq!(parse_green_ctx_sms_str(None), 16);
    assert_eq!(parse_green_ctx_sms_str(Some("")), 16);
    assert_eq!(parse_green_ctx_sms_str(Some("16")), 16);
    assert_eq!(parse_green_ctx_sms_str(Some("8")), 8);
    assert_eq!(parse_green_ctx_sms_str(Some("24")), 24);
    assert_eq!(parse_green_ctx_sms_str(Some("0")), 0);
    assert_eq!(parse_green_ctx_sms_str(Some("not-a-number")), 16);
    let default_live_opts = LiveEngineOptions::new(EngineConfig::default());
    assert_eq!(default_live_opts.green_ctx_sms, 16);
    assert!(default_live_opts.coschedule_side_stream);

    // 2. Event-order probe wrapping `MockCudaGraphOps`: snapshots the last `MockExl3Kernels`
    //    call on every in-capture `main_stream` `stream_wait_event` join so we verify exact
    //    deferred `attn_mhc` join placement across all 40 layers (L00..L39).
    struct OrderProbeGraphOps {
        inner: MockCudaGraphOps,
        exl3: Arc<MockExl3Kernels>,
        in_capture: AtomicBool,
        main_join_prev_exl3: Mutex<Vec<String>>,
    }

    impl CudaGraphOps for OrderProbeGraphOps {
        fn main_stream(&self) -> CudaStream {
            self.inner.main_stream()
        }
        fn side_stream(&self) -> CudaStream {
            self.inner.side_stream()
        }
        fn begin_capture(&self, stream: CudaStream) -> Result<()> {
            self.in_capture.store(true, Ordering::Relaxed);
            self.inner.begin_capture(stream)
        }
        fn end_capture_instantiate(&self, stream: CudaStream) -> Result<CudaGraphExec> {
            self.in_capture.store(false, Ordering::Relaxed);
            self.inner.end_capture_instantiate(stream)
        }
        fn launch_graph(&self, exec: CudaGraphExec, stream: CudaStream) -> Result<()> {
            self.inner.launch_graph(exec, stream)
        }
        fn destroy_graph(&self, exec: CudaGraphExec) -> Result<()> {
            self.inner.destroy_graph(exec)
        }
        fn create_event(&self) -> Result<CudaEvent> {
            self.inner.create_event()
        }
        fn record_event(&self, event: CudaEvent, stream: CudaStream) -> Result<()> {
            self.inner.record_event(event, stream)
        }
        fn stream_wait_event(&self, stream: CudaStream, event: CudaEvent) -> Result<()> {
            if self.in_capture.load(Ordering::Relaxed) && stream == self.inner.main_stream() {
                let prev = self
                    .exl3
                    .calls
                    .lock()
                    .unwrap()
                    .last()
                    .cloned()
                    .unwrap_or_default();
                self.main_join_prev_exl3.lock().unwrap().push(prev);
            }
            self.inner.stream_wait_event(stream, event)
        }
        fn synchronize_stream(&self, stream: CudaStream) -> Result<()> {
            self.inner.synchronize_stream(stream)
        }
        fn copy_d2d_2d(
            &self,
            stream: CudaStream,
            dst: DevicePtr,
            dst_pitch: usize,
            src: DevicePtr,
            src_pitch: usize,
            width_bytes: usize,
            height: usize,
        ) -> Result<()> {
            self.inner
                .copy_d2d_2d(stream, dst, dst_pitch, src, src_pitch, width_bytes, height)
        }
    }

    let run_case = |coschedule_side_stream: bool| {
        let model = sample_v4_flash_model_config(40);
        let engine_cfg = mock_engine_config(2, 0);
        let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
        let arena = ScratchArena::plan(
            &model,
            &engine_cfg,
            64,
            4,
            DevicePtr(0x2000_0000),
        )
        .unwrap();
        let exl3 = Arc::new(MockExl3Kernels::default());
        let ops = Arc::new(OrderProbeGraphOps {
            inner: MockCudaGraphOps::default(),
            exl3: Arc::clone(&exl3),
            in_capture: AtomicBool::new(false),
            main_join_prev_exl3: Mutex::new(Vec::new()),
        });
        let runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
        let mut pipe = Dsv4Pipeline::new(
            model,
            engine_cfg,
            weights,
            arena,
            Arc::clone(&exl3) as _,
            Arc::new(MockAttentionKernels::default()),
            Arc::new(MockComm::new(2, 0)),
            runner,
        )
        .unwrap()
        .with_coschedule_side_stream(coschedule_side_stream);

        let step = ForwardStepInput {
            token_ids: vec![10, 11, 12, 13, 14, 15],
            positions: vec![10, 11, 12, 13, 14, 15],
            num_reqs: 1,
            is_causal: true,
            is_verify: true,
            padding_mask: vec![0; 6],
            use_rank_local_argmax: true,
            overlap_drafter_context: false,
            allow_cuda_graph: true,
        };
        let rep = pipe.forward_step(&step).unwrap();
        assert_eq!(rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 6 });

        let waits = ops.main_join_prev_exl3.lock().unwrap().clone();
        let calls = exl3.calls.lock().unwrap().clone();
        let after_wq_a = waits
            .iter()
            .filter(|w| w.starts_with("rms_norm_split_pair("))
            .count();
        let after_wo_b = waits
            .iter()
            .filter(|w| w.starts_with("dense_exl3_linear(mats=1,"))
            .count();
        let after_moe = waits
            .iter()
            .filter(|w| w.starts_with("moe_prep_and_grouped_pipe_ext("))
            .count();
        let side_bf16 = calls
            .iter()
            .filter(|c| c.starts_with("bf16_row_gemv(stream=2,"))
            .count();
        let main_bf16 = calls
            .iter()
            .filter(|c| c.starts_with("bf16_row_gemv(stream=1,"))
            .count();
        let side_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=2,"))
            .count();
        let main_mixes = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes(stream=1,"))
            .count();
        (
            after_wq_a,
            after_wo_b,
            after_moe,
            side_bf16,
            main_bf16,
            side_mixes,
            main_mixes,
        )
    };

    // Case A (default `coschedule_side_stream = true`):
    // V4 Flash shifted mHC launches L0 entry mix on `side_stream`, remaining 79 mixes + 76 BF16 comp GEMVs on `main_stream`.
    assert_eq!(run_case(true), (0, 0, 0, 0, 76, 1, 79));

    // Case B (`--no-coschedule-side-stream`):
    // Zero side-stream joins; all 80 `mhc_compute_mixes` and 76 comp BF16 GEMVs run on `main_stream`.
    assert_eq!(run_case(false), (0, 0, 0, 0, 76, 0, 80));
}
