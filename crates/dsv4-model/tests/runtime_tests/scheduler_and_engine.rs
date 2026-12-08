// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn scheduler_prefill_yield_gauges_abort_and_tp2_coordination() {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 5);
    sched_cfg.prefill_chunk_size = 100;
    sched_cfg.short_prompt_threshold = 40;
    sched_cfg.yield_every_chunks = 1;
    sched_cfg.max_consecutive_yields = 2;

    let mut sched = Scheduler::new(sched_cfg, kv, Arc::clone(&metrics));

    // Enqueue 1 short request (20 tokens) + 1 long cold prompt (350 tokens).
    let (tx_short, _rx_short) = mpsc::unbounded_channel();
    let (tx_long, _rx_long) = mpsc::unbounded_channel();
    let (tx_cutin, _rx_cutin) = mpsc::unbounded_channel();
    let (tx_abort, rx_abort) = mpsc::unbounded_channel();

    let id_long = sched
        .enqueue(
            mock_generate_request("long", vec![20; 350], 8),
            tx_long,
        )
        .unwrap();
    let id_short = sched
        .enqueue(
            mock_generate_request("short", vec![21; 20], 8),
            tx_short,
        )
        .unwrap();
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 2);

    // Step 1: short request cuts in ahead of long prefill!
    let plan1 = sched.prepare_next_step().unwrap();
    assert_eq!(plan1.kind, StepKind::PrefillChunk);
    assert_eq!(plan1.entries[0].seq_id, id_short);
    assert!(plan1.entries[0].is_prefill_final);
    assert!(sched.stats().short_request_cut_ins >= 1);
    assert_eq!(metrics.num_requests_running.load(Ordering::Relaxed), 2);
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 0);

    // Mark short request prefill complete so it becomes an active decode stream.
    sched.running_seq_mut(id_short).unwrap().prefill_cursor = 20;

    // Step 2: long prefill runs 1 chunk (since chunks_since_decode == 1, yields to active decode!).
    let plan2 = sched.prepare_next_step().unwrap();
    assert_eq!(plan2.kind, StepKind::DecodeVerify);
    assert!(plan2.yielded_long_prefill);
    assert_eq!(plan2.entries[0].seq_id, id_short);
    assert_eq!(sched.stats().prefill_yields_to_decode, 1);

    // Step 3: now chunks_since_decode == 0 -> long prefill gets a chunk of 100 tokens!
    let plan3 = sched.prepare_next_step().unwrap();
    assert_eq!(plan3.kind, StepKind::PrefillChunk);
    assert_eq!(plan3.entries[0].seq_id, id_long);
    assert_eq!(plan3.entries[0].token_ids.len(), 100);
    sched.running_seq_mut(id_long).unwrap().prefill_cursor = 100;

    // Newly arriving short request cuts in while long prefill has 250 tokens remaining!
    let id_cutin = sched
        .enqueue(
            mock_generate_request("cutin", vec![22; 16], 4),
            tx_cutin,
        )
        .unwrap();
    let plan4 = sched.prepare_next_step().unwrap();
    assert_eq!(plan4.kind, StepKind::PrefillChunk);
    assert_eq!(plan4.entries[0].seq_id, id_cutin);

    // Client disconnect aborts immediately and drops gauges cleanly!
    let _id_abort = sched
        .enqueue(
            mock_generate_request("abort", vec![23; 10], 4),
            tx_abort,
        )
        .unwrap();
    drop(rx_abort);
    assert_eq!(sched.reap_cancelled(), 1);

    // Finish all remaining sequences -> gauges strictly 0!
    sched.finish_sequence(id_short, true);
    sched.finish_sequence(id_long, true);
    sched.finish_sequence(id_cutin, true);
    assert_eq!(metrics.num_requests_running.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.request_success_total.load(Ordering::Relaxed), 3);

    // TP2 step-plan and confgate cap broadcast verification.
    let hub = InMemoryTpHub::new(2).unwrap();
    let ch0 = hub.rank_channel(0).unwrap();
    let ch1 = hub.rank_channel(1).unwrap();

    let sent_plan = plan2.clone();
    let t1 = std::thread::spawn(move || {
        let recv_plan = ch1.broadcast_step_plan(None).unwrap().unwrap();
        let (agreed_caps, mismatches) = ch1.broadcast_caps(&[4, 1]).unwrap();
        (recv_plan, agreed_caps, mismatches)
    });
    let r0_plan = ch0.broadcast_step_plan(Some(&sent_plan)).unwrap().unwrap();
    let (r0_caps, r0_mis) = ch0.broadcast_caps(&[2, 1]).unwrap();
    let (r1_plan, r1_caps, r1_mis) = t1.join().unwrap();

    assert_eq!(r0_plan, sent_plan);
    assert_eq!(r1_plan, sent_plan);
    assert_eq!(r0_caps, vec![2, 1]);
    assert_eq!(r1_caps, vec![2, 1]);
    assert_eq!(r0_mis, 0);
    assert_eq!(r1_mis, 1); // rank 1's local 4 differed from rank 0's 2!

    // Real TCP rendezvous loopback handshake (`TcpRendezvousChannel`).
    let probe_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rdv_addr = probe_listener.local_addr().unwrap().to_string();
    drop(probe_listener);

    let rdv_addr_r0 = rdv_addr.clone();
    let plan_for_tcp = sent_plan.clone();
    let h0 = std::thread::spawn(move || {
        let ch = dsv4_model::TcpRendezvousChannel::connect(2, 0, &rdv_addr_r0).unwrap();
        let p = ch.broadcast_step_plan(Some(&plan_for_tcp)).unwrap().unwrap();
        let caps = ch.broadcast_caps(&[3, 2]).unwrap();
        let _ = ch.broadcast_step_plan(None).unwrap();
        (p, caps)
    });
    // Retry briefly until rank 0 binds the ephemeral loopback port.
    let ch1 = loop {
        match dsv4_model::TcpRendezvousChannel::connect(2, 1, &rdv_addr) {
            Ok(c) => break c,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
    };
    let r1_tcp_plan = ch1.broadcast_step_plan(None).unwrap().unwrap();
    let (r1_tcp_caps, r1_tcp_mis) = ch1.broadcast_caps(&[5, 2]).unwrap();
    assert!(ch1.broadcast_step_plan(None).unwrap().is_none());
    let (r0_tcp_plan, (r0_tcp_caps, r0_tcp_mis)) = h0.join().unwrap();
    assert_eq!(r0_tcp_plan, sent_plan);
    assert_eq!(r1_tcp_plan, sent_plan);
    assert_eq!(r0_tcp_caps, vec![3, 2]);
    assert_eq!(r1_tcp_caps, vec![3, 2]);
    assert_eq!(r0_tcp_mis, 0);
    assert_eq!(r1_tcp_mis, 1);
}

#[test]
fn thinking_filter_and_end_to_end_speculative_engine_steps() {
    // 1. ThinkingFilter zero-leak guarantee when thinking is OFF (even with split tags!).
    let mut off = ThinkingFilter::new(false);
    let mut visible = String::new();
    for chunk in ["<thi", "nk>secret", " plan</th", "ink>391", "</think>"] {
        for p in off.push_piece(chunk) {
            assert!(!p.is_thinking);
            visible.push_str(&p.text);
        }
    }
    for p in off.flush() {
        assert!(!p.is_thinking);
        visible.push_str(&p.text);
    }
    assert_eq!(visible, "391");
    assert!(!visible.contains("<think>"));
    assert!(!visible.contains("</think>"));

    // 2. ThinkingFilter separation when thinking is ON.
    let mut on = ThinkingFilter::new(true);
    let mut reasoning = String::new();
    let mut answer = String::new();
    for chunk in ["<think>", "step 1", "</think>", "391"] {
        for p in on.push_piece(chunk) {
            if p.is_thinking {
                reasoning.push_str(&p.text);
            } else {
                answer.push_str(&p.text);
            }
        }
    }
    for p in on.flush() {
        if p.is_thinking {
            reasoning.push_str(&p.text);
        } else {
            answer.push_str(&p.text);
        }
    }
    assert_eq!(reasoning, "step 1");
    assert_eq!(answer, "391");

    // 3. Full Dsv4Engine multi-step speculative decode run with draft mismatch -> exact target output.
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(&model, &engine_cfg, 64, 5, DevicePtr(0x2000_0000)).unwrap();
    let (pipe, backends) =
        build_mock_pipeline(&model, &engine_cfg, Arc::clone(&weights), arena.clone(), true)
            .unwrap();
    let confgate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    let drafter = build_mock_drafter(
        &model,
        &engine_cfg,
        confgate,
        weights,
        arena,
        &backends,
        true,
    )
    .unwrap();
    let (sched, metrics) = build_mock_scheduler(&model, &engine_cfg, 5).unwrap();
    let tok: Arc<dyn ChatTokenizer> = Arc::new(MockTokenizer::new());
    let mut logits_model = MockLogitsModel::new(model.vocab_size, vec![7, 8, 11, 6, 1]); // "hello world!391<eos>"
    logits_model.draft_mismatch_step = Some(1); // force draft rejection at pos 1
    let logits: Arc<dyn LogitsBackend> = Arc::new(logits_model);

    let mut engine = Dsv4Engine::new(
        pipe,
        Some(drafter),
        sched,
        Arc::new(LocalTpChannel),
        Arc::clone(&tok),
        logits,
        Arc::clone(&metrics),
    );

    let prompt_tokens = tok
        .encode_chat(&[serde_json::json!({"role": "user", "content": "hi"})], false, true)
        .unwrap();
    let (tx, mut rx) = mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "spec-e2e".to_owned(),
                prompt_tokens,
                max_tokens: 16,
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx,
        )
        .unwrap();

    while engine.step_once().unwrap().is_some() {}

    let mut emitted_ids = Vec::new();
    let mut emitted_text = String::new();
    while let Ok(item) = rx.try_recv() {
        let d = item.unwrap();
        emitted_ids.push(d.token_id);
        emitted_text.push_str(&d.text);
    }
    assert_eq!(emitted_ids, vec![7, 8, 11, 6, 1]);
    assert_eq!(emitted_text, "hello world!391");
    assert_eq!(metrics.generation_tokens_total.load(Ordering::Relaxed), 5);
    assert!(metrics.spec_decode_num_drafts_total.load(Ordering::Relaxed) >= 1);
    assert!(metrics.spec_decode_num_accepted_tokens_total.load(Ordering::Relaxed) >= 1);
    assert_eq!(metrics.num_requests_running.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.request_success_total.load(Ordering::Relaxed), 1);
    assert_eq!(engine.thinking_filters_len(), 0);

    // Verify `Dsv4Runtime::encode_raw` delegates directly to `ChatTokenizer::encode_raw` when `raw_encoder` is unset!
    let rt_tokio = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt_tokio.block_on(async {
        let (rt, _) = dsv4_model::mock::build_mock_runtime(vec![12, 1], 4, false).unwrap();
        let raw_no_bos =
            dsv4_model::InferenceRuntime::encode_raw(rt.as_ref(), "hello", false).unwrap();
        let raw_with_bos =
            dsv4_model::InferenceRuntime::encode_raw(rt.as_ref(), "hello", true).unwrap();
        assert_eq!(raw_no_bos.len(), 5);
        assert_eq!(raw_with_bos.len(), 6);
        assert_eq!(raw_with_bos[0], 0);
        assert_eq!(&raw_with_bos[1..], &raw_no_bos[..]);
    });
}

#[tokio::test]
async fn error_path_fails_clients_frees_kv_and_resets_gauges() {
    struct FailingLogits;
    impl LogitsBackend for FailingLogits {
        fn eval_target_rows(&self, _: &[u32], _: usize, _: &[u32]) -> dsv4_core::Result<Vec<Vec<f32>>> {
            Err(dsv4_core::EngineError::Capacity("injected step failure".to_owned()))
        }
        fn eval_draft_proposal(
            &self,
            _: &[u32],
            _: u32,
            _: usize,
            _: f32,
            _: Option<u64>,
        ) -> dsv4_core::Result<dsv4_model::DraftProposal> {
            Err(dsv4_core::EngineError::Capacity("injected draft failure".to_owned()))
        }
    }

    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        kv_cache_budget_bytes: 64 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        64,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        Arc::new(MockExl3Kernels::default()),
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, false),
    )
    .unwrap();
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        kv,
        Arc::clone(&metrics),
    );
    let eng = Dsv4Engine::new(
        pipe,
        None,
        sched,
        Arc::new(LocalTpChannel),
        Arc::new(MockTokenizer::new()),
        Arc::new(FailingLogits),
        Arc::clone(&metrics),
    );

    let rt = Dsv4Runtime::start(eng, 64);
    use dsv4_model::InferenceRuntime as _;
    let mut rx = rt
        .submit(GenerateRequest {
            request_id: "fail-req".to_owned(),
            prompt_tokens: vec![0, 12, 13, 5],
            max_tokens: 4,
            ..GenerateRequest::default()
        })
        .unwrap();

    // Must receive explicit Err promptly (no hang, no infinite spin) and busy gauges must return to 0!
    let msg = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .expect("must not hang on step error")
        .expect("channel must deliver error before close");
    assert!(msg.is_err());

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(metrics.num_requests_running.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.request_success_total.load(Ordering::Relaxed), 0);
}

#[test]
fn chunk_2048_arena_budget_lm_head_modes_and_chunked_prompt_logprobs() {
    use dsv4_model::{
        DraftProposal, DraftSeqInput, LiveGpuBridge, LmHeadMode, StepPlan, StepSeqEntry,
        UnusedLogitsBackend, DEFAULT_LM_HEAD_MAX_ROWS,
    };

    // 1. Real V4 Flash vocab=129,280 ScratchArena memory footprint at max_rows=2048:
    //    `lm_head_logits` + `lm_head_logits_full` stay capped at 64 rows (NOT 2048 rows!),
    //    keeping TP=2 arena < 0.85 GiB (~805 MiB) and TP=1 arena < 1.05 GiB (~1,021 MiB).
    let mut full_dsv4 = sample_v4_flash_model_config(40);
    full_dsv4.vocab_size = 129_280;
    let engine_tp2 = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 262_144,
        ..mock_engine_config(2, 0)
    };
    let arena_tp2 = ScratchArena::plan(
        &full_dsv4,
        &engine_tp2,
        2048,
        5,
        DevicePtr(0x1000_0000),
    )
    .unwrap();
    assert_eq!(arena_tp2.dims.max_rows, 2048);
    assert_eq!(arena_tp2.dims.lm_head_max_rows, DEFAULT_LM_HEAD_MAX_ROWS);
    println!(
        "ScratchArena(chunk=2048, TP=2): device_bytes={} ({:.2} MiB / {:.4} GiB)",
        arena_tp2.device_bytes,
        arena_tp2.device_bytes as f64 / (1024.0 * 1024.0),
        arena_tp2.device_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    assert!(
        arena_tp2.device_bytes < 850 * 1024 * 1024,
        "TP=2 ScratchArena at chunk=2048 should stay < 850 MiB, got {:.2} MiB",
        arena_tp2.device_bytes as f64 / (1024.0 * 1024.0)
    );
    // `lm_head_logits` is [64, 64640] BF16 (~7.89 MiB), NOT [2048, 64640] (~252.5 MiB).
    let local_logits_span = arena_tp2.head.lm_head_logits_full.0 - arena_tp2.head.lm_head_logits.0;
    assert!(local_logits_span < 16 * 1024 * 1024);
    assert_eq!(arena_tp2.head.aux_hidden_taps[0], arena_tp2.head.aux_hidden_concat);

    let engine_tp1 = EngineConfig {
        tp_size: 1,
        ..engine_tp2.clone()
    };
    let arena_tp1 = ScratchArena::plan(
        &full_dsv4,
        &engine_tp1,
        2048,
        5,
        DevicePtr(0x1000_0000),
    )
    .unwrap();
    println!(
        "ScratchArena(chunk=2048, TP=1): device_bytes={} ({:.2} MiB / {:.4} GiB)",
        arena_tp1.device_bytes,
        arena_tp1.device_bytes as f64 / (1024.0 * 1024.0),
        arena_tp1.device_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    assert!(
        arena_tp1.device_bytes < 1050 * 1024 * 1024,
        "TP=1 ScratchArena at chunk=2048 should stay < 1050 MiB, got {:.2} MiB",
        arena_tp1.device_bytes as f64 / (1024.0 * 1024.0)
    );

    // 2. Pipeline `LmHeadMode::{LastRowOnly, Skip, DeferredChunked, AllRows}` checks on 256-row prefill.
    let model = sample_v4_flash_model_config(4);
    let lossy_engine = EngineConfig {
        lossy: LossyFlags {
            ..LossyFlags::default()
        },
        ..mock_engine_config(2, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &lossy_engine,
        256,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        lossy_engine.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&comm) as _,
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &lossy_engine, false),
    )
    .unwrap();

    let prefill_256 = ForwardStepInput {
        token_ids: vec![7; 256],
        positions: (0..256).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 256],
        use_rank_local_argmax: true,
        overlap_drafter_context: false,
        allow_cuda_graph: false,
    };

    // LastRowOnly: projects strictly 1 row through lm_head + greedy_argmax.
    let rep_last = pipe
        .forward_step_with_lm_head(&prefill_256, LmHeadMode::LastRowOnly)
        .unwrap();
    assert_eq!(rep_last.lm_head_rows, 1);
    assert!(rep_last.used_rank_local_argmax);
    assert_eq!(comm.greedy_argmaxes.load(Ordering::Relaxed), 1);
    assert!(exl3
        .calls
        .lock()
        .unwrap()
        .iter()
        .any(|c| c.starts_with("wfmt_dense_linear(fmt=0,m=1,")));

    // Skip: skips lm_head + argmax completely.
    exl3.calls.lock().unwrap().clear();
    let rep_skip = pipe
        .forward_step_with_lm_head(&prefill_256, LmHeadMode::Skip)
        .unwrap();
    assert_eq!(rep_skip.lm_head_rows, 0);
    assert!(!rep_skip.used_rank_local_argmax);
    assert_eq!(comm.greedy_argmaxes.load(Ordering::Relaxed), 1);

    // DeferredChunked: skips lm_head AND suppresses `decoder_tail_prefill` so all 256 hidden rows remain intact.
    let rep_def = pipe
        .forward_step_with_lm_head(&prefill_256, LmHeadMode::DeferredChunked)
        .unwrap();
    assert_eq!(rep_def.lm_head_rows, 0);

    // AllRows full logits with rows > lm_head_max_rows fails loudly instead of overflowing arena.
    let mut prefill_full_lp = prefill_256.clone();
    prefill_full_lp.use_rank_local_argmax = false;
    assert!(pipe
        .forward_step_with_lm_head(&prefill_full_lp, LmHeadMode::AllRows)
        .is_err());

    // 3. End-to-end `Dsv4Engine` + mock `LiveGpuBridge`: 150-token `prompt_logprobs` streams in
    //    `64 + 64 + 22` micro-chunks via `eval_lm_head_chunk` with exact 150-position coverage!
    struct ChunkedBridge {
        vocab: usize,
        chunks_seen: std::sync::Mutex<Vec<(usize, usize, bool)>>,
    }
    impl LiveGpuBridge for ChunkedBridge {
        fn execute_cow_copies(&self, _: &[(u32, u32, usize)]) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn stage_forward_inputs(&self, _: &StepPlan, _: usize) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn read_target_argmax_slice(&self, _: usize, count: usize) -> dsv4_core::Result<Vec<u32>> {
            Ok(vec![1; count])
        }
        fn read_target_logits_slice(
            &self,
            _: usize,
            count: usize,
            _: usize,
            _: bool,
        ) -> dsv4_core::Result<Vec<Vec<f32>>> {
            let mut row = vec![-1.0f32; self.vocab];
            row[1] = 8.0; // EOS
            Ok(vec![row; count])
        }
        fn eval_lm_head_chunk(
            &self,
            start_row: usize,
            count: usize,
            readback_host: bool,
        ) -> dsv4_core::Result<Vec<Vec<f32>>> {
            self.chunks_seen
                .lock()
                .unwrap()
                .push((start_row, count, readback_host));
            if !readback_host {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity(count);
            for offset in 0..count {
                let mut row = vec![-1.0f32; self.vocab];
                // Make last row pick EOS (1), earlier rows vary deterministically by row index.
                let winner = if start_row + offset == 149 {
                    1
                } else {
                    10 + ((start_row + offset) % 20)
                };
                row[winner] = 6.0;
                out.push(row);
            }
            Ok(out)
        }
        fn on_prefill_final(&self, _: &StepSeqEntry, _: Option<u64>) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn stage_draft_inputs(
            &self,
            _: &[DraftSeqInput],
            _: usize,
            _: u32,
            _: usize,
        ) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn finish_draft_proposals(
            &self,
            _: &[DraftSeqInput],
            _: usize,
            _: &ConfGateConfig,
        ) -> dsv4_core::Result<Vec<(DraftProposal, i32)>> {
            Ok(Vec::new())
        }
        fn synchronize(&self) -> dsv4_core::Result<()> {
            Ok(())
        }
    }

    let engine_lp_cfg = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let weights_lp = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena_lp = ScratchArena::plan(
        &model,
        &engine_lp_cfg,
        256,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let pipe_lp = Dsv4Pipeline::new(
        model.clone(),
        engine_lp_cfg.clone(),
        weights_lp,
        arena_lp,
        Arc::new(MockExl3Kernels::default()),
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_lp_cfg, false),
    )
    .unwrap();
    let kv_lp = KvCacheManager::from_configs(&model, &engine_lp_cfg).unwrap();
    let sched_lp = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_lp_cfg, 0),
        kv_lp,
        Arc::clone(&metrics),
    );
    let bridge = Arc::new(ChunkedBridge {
        vocab: model.vocab_size,
        chunks_seen: std::sync::Mutex::new(Vec::new()),
    });
    let mut eng = Dsv4Engine::new(
        pipe_lp,
        None,
        sched_lp,
        Arc::new(LocalTpChannel),
        Arc::new(MockTokenizer::new()),
        Arc::new(UnusedLogitsBackend),
        Arc::clone(&metrics),
    )
    .with_live_bridge(Arc::clone(&bridge) as _);

    let prompt_150: Vec<u32> = (0..150).map(|i| 10 + (i % 20) as u32).collect();
    let (tx, mut rx) = mpsc::unbounded_channel();
    eng.enqueue(
        GenerateRequest {
            request_id: "plp-150".to_owned(),
            prompt_tokens: prompt_150,
            max_tokens: 4,
            prompt_logprobs: Some(5),
            ..GenerateRequest::default()
        },
        tx,
    )
    .unwrap();
    let sum = eng.step_once().unwrap().unwrap();
    assert_eq!(sum.forward_report.lm_head_rows, 0);
    assert_eq!(
        *bridge.chunks_seen.lock().unwrap(),
        vec![(0, 64, true), (64, 64, true), (128, 22, true)]
    );
    let delta = rx.try_recv().unwrap().unwrap();
    assert_eq!(delta.token_id, 1);
    let plp = delta.prompt_logprobs.expect("prompt_logprobs populated");
    assert_eq!(plp.len(), 150);
    assert!(plp[0].is_none());
    for pos in 1..150 {
        assert!(plp[pos].is_some(), "missing prompt_logprobs at pos {pos}");
    }
}

#[test]
fn prefill_2048_idle_vs_512_decode_yield_and_long_context_indexer_cap() {

    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 512 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 5);
    assert_eq!(sched_cfg.prefill_chunk_size, 4096);
    assert_eq!(sched_cfg.decode_yield_prefill_chunk_size, 512);
    let idx_budget = 2048 * 36_864;
    sched_cfg.max_indexer_logits_elems = Some(idx_budget);

    // Verify long-context indexer budget math: full 2048 up to 36K, capped at 128K/262K.
    assert_eq!(sched_cfg.compute_prefill_chunk_len(false, 0, 2048), 2048);
    assert_eq!(
        sched_cfg.compute_prefill_chunk_len(false, 32_768, 4096),
        2048
    );
    let c_128k = sched_cfg.compute_prefill_chunk_len(false, 131_072, 4096);
    assert!(c_128k <= 576 && c_128k >= 256);
    assert!(c_128k * ((131_072 + c_128k).div_ceil(8) * 8) <= idx_budget);
    let c_262k = sched_cfg.compute_prefill_chunk_len(false, 260_000, 2048);
    assert!(c_262k >= 256);
    assert!(c_262k * ((260_000 + c_262k).div_ceil(8) * 8) <= idx_budget);

    let mut sched = Scheduler::new(sched_cfg, kv, Arc::clone(&metrics));

    // 1. Idle-GPU cold 2048-token prefill runs as ONE full 2048-token chunk!
    let (tx_cold, _rx_cold) = mpsc::unbounded_channel();
    let id_cold = sched
        .enqueue(
            mock_generate_request("cold-2048", vec![42; 2048], 16),
            tx_cold,
        )
        .unwrap();
    let plan_cold = sched.prepare_next_step().unwrap();
    assert_eq!(plan_cold.kind, StepKind::PrefillChunk);
    assert_eq!(plan_cold.entries[0].seq_id, id_cold);
    assert_eq!(plan_cold.entries[0].token_ids.len(), 2048);
    assert!(plan_cold.entries[0].is_prefill_final);

    // Transition `id_cold` into active decoding.
    sched.running_seq_mut(id_cold).unwrap().prefill_cursor = 2048;

    // 2. While `id_cold` is actively decoding, a new 2048-token prompt arrives ->
    //    MUST throttle to 512-token chunks and yield to decode after each chunk!
    let (tx_second, _rx_second) = mpsc::unbounded_channel();
    let id_second = sched
        .enqueue(
            mock_generate_request("second-2048", vec![43; 2048], 16),
            tx_second,
        )
        .unwrap();

    // Step 2: `prefill_chunks_since_decode == 1` -> immediately yields to active decode stream first!
    let plan_yield1 = sched.prepare_next_step().unwrap();
    assert_eq!(plan_yield1.kind, StepKind::DecodeVerify);
    assert!(plan_yield1.yielded_long_prefill);
    assert_eq!(plan_yield1.entries[0].seq_id, id_cold);

    // Step 3: `id_second` runs a 512-token chunk (NOT 2048!) while `id_cold` is decoding.
    let plan_chunk1 = sched.prepare_next_step().unwrap();
    assert_eq!(plan_chunk1.kind, StepKind::PrefillChunk);
    assert_eq!(plan_chunk1.entries[0].seq_id, id_second);
    assert_eq!(plan_chunk1.entries[0].token_ids.len(), 512);
    assert!(!plan_chunk1.entries[0].is_prefill_final);
    sched.running_seq_mut(id_second).unwrap().prefill_cursor = 512;

    // Step 4: yields back to `id_cold` decode after the single 512-token chunk!
    let plan_yield2 = sched.prepare_next_step().unwrap();
    assert_eq!(plan_yield2.kind, StepKind::DecodeVerify);
    assert!(plan_yield2.yielded_long_prefill);
    assert_eq!(plan_yield2.entries[0].seq_id, id_cold);

    // Step 5: `id_cold` finishes -> GPU has zero active decode streams -> `id_second`'s remaining
    // 1536 tokens immediately finish in ONE full chunk (<= 2048) instead of 3x512!
    sched.finish_sequence(id_cold, true);
    let plan_tail = sched.prepare_next_step().unwrap();
    assert_eq!(plan_tail.kind, StepKind::PrefillChunk);
    assert_eq!(plan_tail.entries[0].seq_id, id_second);
    assert_eq!(plan_tail.entries[0].token_ids.len(), 1536);
    assert!(plan_tail.entries[0].is_prefill_final);

    sched.finish_sequence(id_second, true);
    assert_eq!(metrics.num_requests_running.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.num_requests_waiting.load(Ordering::Relaxed), 0);
}

#[test]
fn concurrency_8_max_num_seqs_4_queueing_and_8_eager_verify_draft() {
    // 1. `--max-num-seqs 4` with 8 concurrent requests: queues 4 running + 4 waiting cleanly.
    let model_4 = sample_v4_flash_model_config(4);
    let eng_4 = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 2048,
        kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..EngineConfig::default()
    };
    let geom_4 = KvPoolGeometry::from_configs(&model_4, &eng_4).unwrap();
    let kv_4 = KvCacheManager::new(geom_4);
    let metrics_4 = Arc::new(MetricsRegistry::new());
    let mut sched_cfg_4 = SchedulerConfig::from_engine_config(&eng_4, 5);
    sched_cfg_4.prefill_chunk_size = 2048;
    sched_cfg_4.decode_yield_prefill_chunk_size = 1024;
    assert_eq!(sched_cfg_4.active_prefill_chunk_limit(false), 2048);
    assert_eq!(sched_cfg_4.active_prefill_chunk_limit(true), 1024);
    let mut sched_4 = Scheduler::new(sched_cfg_4, kv_4, Arc::clone(&metrics_4));

    let mut rxs = Vec::new();
    let mut ids = Vec::new();
    for i in 0..8usize {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        rxs.push(rx);
        let id = sched_4
            .enqueue(
                GenerateRequest {
                    request_id: format!("c8-{i}"),
                    prompt_tokens: (1..=64u32).collect(),
                    max_tokens: 4,
                    cache_salt: Some(format!("salt-{i}")),
                    ..GenerateRequest::default()
                },
                tx,
            )
            .unwrap();
        ids.push(id);
    }
    let _p = sched_4.prepare_next_step().unwrap();
    assert_eq!(metrics_4.num_requests_running.load(Ordering::Relaxed), 4);
    assert_eq!(metrics_4.num_requests_waiting.load(Ordering::Relaxed), 4);
    for id in &ids[..4] {
        sched_4.finish_sequence(*id, true);
    }
    let _p2 = sched_4.prepare_next_step().unwrap();
    assert_eq!(metrics_4.num_requests_running.load(Ordering::Relaxed), 4);
    assert_eq!(metrics_4.num_requests_waiting.load(Ordering::Relaxed), 0);
    for id in &ids[4..] {
        sched_4.finish_sequence(*id, true);
    }
    assert_eq!(metrics_4.num_requests_running.load(Ordering::Relaxed), 0);
    assert_eq!(metrics_4.num_requests_waiting.load(Ordering::Relaxed), 0);

    // 2. `--max-num-seqs 8` with `spec=true` (`n_spec = 5` -> 48 verify rows, 40 draft rows):
    //    `ScratchArena` sizes `max_rows`/`lm_head_max_rows >= 48` & `draft_max_rows == 40`, and
    //    both `Dsv4Pipeline` (48 > 24) and `DsparkDrafter` (40 > 24) cleanly fall back to Eager!
    let model_8 = sample_v4_flash_model_config(40);
    let eng_8 = EngineConfig {
        tp_size: 2,
        max_num_seqs: 8,
        ..EngineConfig::default()
    };
    let arena_8 = ScratchArena::plan(
        &model_8,
        &eng_8,
        32, // deliberately smaller than 48 to prove `ScratchArena::plan` grows to verify_max_rows!
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    assert!(arena_8.dims.max_rows >= 48);
    assert!(arena_8.dims.lm_head_max_rows >= 48);
    assert_eq!(arena_8.dims.draft_max_rows, 40);

    let weights_8 = Arc::new(ModelWeights::synthetic_for_config(&model_8, 2).unwrap());
    let exl3_8 = Arc::new(MockExl3Kernels::default());
    let attn_8 = Arc::new(MockAttentionKernels::default());
    let comm_8 = Arc::new(MockComm::new(2, 0));
    let ops_8 = Arc::new(MockCudaGraphOps::default());
    let runner_8 = CudaGraphRunner::new(ops_8, &eng_8, true);

    let mut pipe_8 = Dsv4Pipeline::new(
        model_8.clone(),
        eng_8.clone(),
        Arc::clone(&weights_8),
        arena_8.clone(),
        Arc::clone(&exl3_8) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn_8) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm_8) as Arc<dyn CommBackend>,
        runner_8,
    )
    .unwrap();

    let verify_48 = ForwardStepInput {
        token_ids: (0..48u32).collect(),
        positions: (0..48i64).collect(),
        num_reqs: 8,
        is_causal: true,
        is_verify: true,
        padding_mask: vec![0; 48],
        use_rank_local_argmax: false,
        overlap_drafter_context: true,
        allow_cuda_graph: true,
    };
    let rep_48 = pipe_8
        .forward_step_with_lm_head(&verify_48, dsv4_model::LmHeadMode::AllRows)
        .unwrap();
    assert_eq!(rep_48.execution_mode, ExecutionMode::Eager { rows: 48 });
    assert_eq!(rep_48.lm_head_rows, 48);
    assert!(rep_48.overlapped_drafter_context);

    let drafter_8 = DsparkDrafter::new(
        model_8,
        eng_8.clone(),
        ConfGateConfig::default_v4_flash(true, 5).unwrap(),
        Arc::clone(&weights_8),
        arena_8,
        Arc::clone(&exl3_8) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn_8) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm_8) as Arc<dyn CommBackend>,
        pipe_8.graph_runner(),
    )
    .unwrap();
    let draft_40 = drafter_8
        .run_draft_step(pipe_8.graph_runner_mut(), 8, true)
        .unwrap();
    assert_eq!(draft_40.execution_mode, ExecutionMode::Eager { rows: 40 });

    // 3. `LiveEngineOptions::decode_yield_chunk_size` default & validation.
    let mut live_opts = dsv4_model::LiveEngineOptions::new(EngineConfig::default());
    assert_eq!(
        live_opts.decode_yield_chunk_size,
        dsv4_model::DEFAULT_DECODE_YIELD_CHUNK_SIZE
    );
    live_opts.decode_yield_chunk_size = 0;
    assert!(live_opts.validate().is_err());

    // 4. `parse_confgate_costs` / `parse_confgate_coef` + `ConfGateMode::Fixed(0)` metric accounting.
    let costs = dsv4_model::parse_confgate_costs("27.2,31.0,34.5,38.1,41.6,44.9").unwrap();
    assert_eq!(costs.len(), 6);
    assert!(dsv4_model::parse_confgate_costs("27.2,0.0,34.5").is_err());
    assert!(dsv4_model::parse_confgate_costs("").is_err());

    let coef7 = dsv4_model::parse_confgate_coef(
        "0.66851,-0.43555,0.65169,-0.77245,0.81818,-0.55607,0.53292,-0.16230,0.66275,-0.19458,0.63542,-0.53950,0.74257,-1.04675",
    )
    .unwrap();
    assert_eq!(coef7, dsv4_model::DEFAULT_V4_FLASH_COEF);
    let coef = coef7[..5].to_vec();
    assert!(dsv4_model::parse_confgate_coef("0.5,-0.1,0.3").is_err());

    let fixed0 = ConfGateConfig {
        mode: ConfGateMode::Fixed(0),
        num_spec_tokens: 5,
        coef,
        cost: costs,
        multi_row_scale: dsv4_model::DEFAULT_DSV4_MULTI_ROW_SCALE,
    };
    fixed0.validate().unwrap();
    assert_eq!(fixed0.compute_cap(&[-0.01; 5]), 0);
    let (mask0, caps0) = build_verify_padding_mask(&[0], &[5], 5, 6, false);
    assert_eq!(caps0, vec![0]);
    assert_eq!(mask0, vec![0, 1, 1, 1, 1, 1]);
    let res0 = rejection_sample_greedy(&[&[0.1, 0.9]], &[1, 2, 3, 4, 5], 0).unwrap();
    assert_eq!(res0.verified_drafts, 0);
    assert_eq!(res0.accepted_drafts, 0);
    assert_eq!(res0.emitted_tokens, vec![1]);
    let m_cap0 = MetricsRegistry::new();
    record_spec_decode_metrics(&m_cap0, &res0, 1);
    assert_eq!(m_cap0.spec_decode_num_drafts_total.load(Ordering::Relaxed), 1);
    assert_eq!(m_cap0.spec_decode_num_draft_tokens_total.load(Ordering::Relaxed), 0);
    assert_eq!(m_cap0.spec_decode_num_accepted_tokens_total.load(Ordering::Relaxed), 0);
    assert_eq!(m_cap0.generation_tokens_total.load(Ordering::Relaxed), 1);
}

#[test]
fn decode_verify_never_commits_uncomputed_bonus_token_at_block_boundary() {
    let mut model = sample_v4_flash_model_config(4);
    model.compress_ratios = vec![0, 0, 4, 4];
    model.index_source_layer_ids = vec![2, 3];
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 4096,
        kv_cache_budget_bytes: 512 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        128,
        0,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(1, 0));
    let graph_ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(graph_ops, &engine_cfg, false);
    let pipeline = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        exl3,
        attn,
        comm,
        runner,
    )
    .unwrap();
    let geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let scheduler = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        KvCacheManager::new(geom),
        Arc::clone(&metrics),
    );
    let mut engine = Dsv4Engine::new(
        pipeline,
        None,
        scheduler,
        Arc::new(LocalTpChannel),
        Arc::new(MockTokenizer::new()),
        Arc::new(MockLogitsModel::new(model.vocab_size, vec![7, 8, 9, 10, 11])),
        metrics,
    );

    // Prompt length 62 (2 tokens shy of `block_size = 64`).
    let (tx, _rx) = mpsc::unbounded_channel();
    let mut req = GenerateRequest::default();
    req.request_id = "boundary-64".to_owned();
    req.prompt_tokens = (10..72u32).collect();
    req.max_tokens = 10;
    req.temperature = 0.0;
    req.ignore_eos = true;
    let seq_id = engine.enqueue(req, tx).unwrap();

    // Step 1: Prefill computes 62 tokens, emits 1st generated token (index 62 -> len 63).
    let s1 = engine.step_once().unwrap().unwrap();
    assert_eq!(s1.plan.kind, StepKind::PrefillChunk);
    assert_eq!(engine.scheduler().running_seq(seq_id).unwrap().tokens.len(), 63);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().num_tokens, 62);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 0);

    // Step 2: Decode computes token index 62 and samples bonus token at index 63 -> `tokens.len() == 64`.
    // Slot 63 has NOT executed on GPU yet, so block 0 MUST NOT be hashed/sealed into `prefix_index`!
    let s2 = engine.step_once().unwrap().unwrap();
    assert_eq!(s2.plan.kind, StepKind::DecodeVerify);
    let mut probe_65 = engine.scheduler().running_seq(seq_id).unwrap().tokens.clone();
    assert_eq!(probe_65.len(), 64);
    probe_65.push(999);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().num_tokens, 63);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 0);
    assert!(
        engine
            .scheduler()
            .kv_cache()
            .peek_prefix_matches(&probe_65, None)
            .is_empty(),
        "block 0 must NOT be sealed into prefix_index before slot 63 executes on GPU"
    );

    // Step 3: Decode computes token index 63 and samples bonus token at index 64 -> `tokens.len() == 65`.
    // Now all 64 slots [0..64) HAVE executed on GPU, so block 0 IS cleanly hashed & sealed!
    let s3 = engine.step_once().unwrap().unwrap();
    assert_eq!(s3.plan.kind, StepKind::DecodeVerify);
    assert_eq!(engine.scheduler().running_seq(seq_id).unwrap().tokens.len(), 65);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().num_tokens, 64);
    assert_eq!(engine.scheduler().kv_cache().seq_state(seq_id).unwrap().hashed_blocks, 1);
    assert_eq!(
        engine
            .scheduler()
            .kv_cache()
            .peek_prefix_matches(&probe_65, None)
            .len(),
        1
    );
}

#[test]
fn pr1252_scheduler_fail_non_last_decoding_seq_no_oob() {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 512,
        kv_cache_budget_bytes: 16 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let mut geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    // Strictly 2 physical blocks (`2 * 64 = 128` tokens total across all running sequences).
    geom.num_blocks = 2;
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        KvCacheManager::new(geom),
        metrics,
    );

    let (tx1, mut rx1) = mpsc::unbounded_channel();
    let (tx2, _rx2) = mpsc::unbounded_channel();
    let s1 = sched
        .enqueue(
            GenerateRequest {
                request_id: "fail-first".to_owned(),
                prompt_tokens: (10..73u32).collect(), // 63 tokens -> uses block 0
                max_tokens: 16,
                ..GenerateRequest::default()
            },
            tx1,
        )
        .unwrap();
    let s2 = sched
        .enqueue(
            GenerateRequest {
                request_id: "survive-second".to_owned(),
                prompt_tokens: vec![20, 21, 22, 23], // 4 tokens -> uses block 1
                max_tokens: 16,
                ..GenerateRequest::default()
            },
            tx2,
        )
        .unwrap();
    sched.admit_waiting();

    // Put BOTH sequences into decoding state:
    // - `s1` (index 0, non-last!) has 65 tokens -> `start_pos=64, need_tokens=65` -> needs a 3rd block -> FAILS!
    // - `s2` (index 1, last!) has 5 tokens -> `need_tokens=5` fits inside its already-allocated block 1 -> SUCCEEDS!
    {
        let seq1 = sched.running_seq_mut(s1).unwrap();
        seq1.prefill_cursor = seq1.prompt_len();
        seq1.tokens.push(99);
        seq1.tokens.push(100);
        seq1.generated_tokens = 2;
        let seq2 = sched.running_seq_mut(s2).unwrap();
        seq2.prefill_cursor = seq2.prompt_len();
        seq2.tokens.push(88);
        seq2.generated_tokens = 1;
    }

    // Must NOT panic OOB when `fail_sequence(s1)` shifts `s2` from index 1 -> 0!
    let plan = sched.prepare_next_step().expect("s2 must still be scheduled");
    assert_eq!(plan.kind, StepKind::DecodeVerify);
    assert_eq!(plan.entries.len(), 1);
    assert_eq!(plan.entries[0].seq_id, s2);
    assert_eq!(sched.num_running(), 1);
    assert!(matches!(rx1.try_recv(), Ok(Err(dsv4_core::EngineError::Capacity(_)))));
}

#[test]
fn pr1252_thinking_filter_prompt_opened_and_utf8_incremental_decoder() {
    use dsv4_model::IncrementalTokenDecoder;

    // 1. Prompt-opened `enable_thinking == true` (`in_think: true`) separates reasoning even with NO `<think>` token!
    let mut on_prompt_open = ThinkingFilter::new(true);
    let mut reasoning = String::new();
    let mut answer = String::new();
    for chunk in ["plan ", "1+1=2", "</th", "ink>The answer is 2"] {
        for p in on_prompt_open.push_piece(chunk) {
            if p.is_thinking {
                reasoning.push_str(&p.text);
            } else {
                answer.push_str(&p.text);
            }
        }
    }
    for p in on_prompt_open.flush() {
        if p.is_thinking {
            reasoning.push_str(&p.text);
        } else {
            answer.push_str(&p.text);
        }
    }
    assert_eq!(reasoning, "plan 1+1=2");
    assert_eq!(answer, "The answer is 2");

    // 2. Tokenizer simulating real `Dsv4ChatTokenizer`:
    //    - `skip_special_tokens=true` strips `</think>` (901), `<think>` (900), and EOS (1),
    //    - multi-byte UTF-8 emoji `"🚀"` (`F0 9F 9A 80`) is split across tokens `10` & `11`,
    //    - 3-byte CJK `"中"` (`E4 B8 AD`) is split across tokens `12` (`"hi" + E4 B8`) & `13` (`AD + "!"`).
    struct SplitUtf8SpecialTokenizer;
    impl ChatTokenizer for SplitUtf8SpecialTokenizer {
        fn encode_chat(
            &self,
            _messages_json: &[serde_json::Value],
            _enable_thinking: bool,
            _add_generation_prompt: bool,
        ) -> dsv4_core::Result<Vec<u32>> {
            Ok(vec![6, 5])
        }
        fn decode_tokens(&self, tokens: &[u32]) -> dsv4_core::Result<String> {
            let mut bytes = Vec::new();
            for &t in tokens {
                match t {
                    1 | 900 | 901 => {} // stripped when `skip_special_tokens = true`
                    10 => bytes.extend_from_slice(&[0xF0, 0x9F]),
                    11 => bytes.extend_from_slice(&[0x9A, 0x80]),
                    12 => {
                        bytes.extend_from_slice(b"hi");
                        bytes.extend_from_slice(&[0xE4, 0xB8]);
                    }
                    13 => {
                        bytes.push(0xAD);
                        bytes.push(b'!');
                    }
                    _ => bytes.push(b'?'),
                }
            }
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
        fn decode_tokens_with_specials(&self, tokens: &[u32]) -> dsv4_core::Result<String> {
            let mut out = String::new();
            for &t in tokens {
                match t {
                    900 => out.push_str("<think>"),
                    901 => out.push_str("</think>"),
                    _ => out.push_str(&self.decode_tokens(&[t])?),
                }
            }
            Ok(out)
        }
        fn vocab_size(&self) -> usize {
            1024
        }
        fn eos_token_id(&self) -> u32 {
            1
        }
        fn think_start_token_id(&self) -> Option<u32> {
            Some(900)
        }
        fn think_end_token_id(&self) -> Option<u32> {
            Some(901)
        }
    }

    // Direct `IncrementalTokenDecoder` check on split UTF-8 + `</think>` special token.
    let tok = SplitUtf8SpecialTokenizer;
    let mut dec = IncrementalTokenDecoder::new();
    assert_eq!(dec.push_token(10, &tok).unwrap(), "");
    assert_eq!(dec.push_token(11, &tok).unwrap(), "🚀");
    assert_eq!(dec.push_token(901, &tok).unwrap(), "</think>");
    assert_eq!(dec.push_token(12, &tok).unwrap(), "hi");
    assert_eq!(dec.push_token(13, &tok).unwrap(), "中!");
    assert_eq!(dec.flush(&tok).unwrap(), "");

    // End-to-end `Dsv4Engine` run with `enable_thinking == true` generating `[10, 11, 901, 12, 13, 1]`.
    let mut model = sample_v4_flash_model_config(4);
    model.vocab_size = 1024;
    let engine_cfg = EngineConfig {
        max_num_seqs: 2,
        max_model_len: 512,
        kv_cache_budget_bytes: 32 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        64,
        0,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let pipeline = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        Arc::new(MockExl3Kernels::default()),
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, false),
    )
    .unwrap();
    let geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let scheduler = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        KvCacheManager::new(geom),
        Arc::clone(&metrics),
    );
    let mut engine = Dsv4Engine::new(
        pipeline,
        None,
        scheduler,
        Arc::new(LocalTpChannel),
        Arc::new(SplitUtf8SpecialTokenizer),
        Arc::new(MockLogitsModel::new(1024, vec![10, 11, 901, 12, 13, 1])),
        metrics,
    );
    let (tx, mut rx) = mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "think-utf8".to_owned(),
                prompt_tokens: vec![6, 5],
                max_tokens: 16,
                enable_thinking: true,
                ..GenerateRequest::default()
            },
            tx,
        )
        .unwrap();
    while engine.step_once().unwrap().is_some() {}
    let mut got_reason = String::new();
    let mut got_content = String::new();
    while let Ok(Ok(delta)) = rx.try_recv() {
        assert!(!delta.text.contains('\u{FFFD}'), "must never emit U+FFFD: {:?}", delta.text);
        if delta.is_thinking {
            got_reason.push_str(&delta.text);
        } else {
            got_content.push_str(&delta.text);
        }
    }
    assert_eq!(got_reason, "🚀");
    assert_eq!(got_content, "hi中!");
    assert_eq!(engine.thinking_filters_len(), 0);
}

#[test]
fn pr1252_unseeded_requests_get_distinct_seeds() {
    use std::collections::HashSet;
    use dsv4_model::next_random_seed;

    // 1. `next_random_seed()` produces non-repeating seeds even in a tight loop.
    let seeds: HashSet<u64> = (0..64).map(|_| next_random_seed()).collect();
    assert_eq!(seeds.len(), 64);

    // 2. `Scheduler::enqueue` materializes distinct concrete seeds when `seed == None`,
    //    while preserving explicit `Some(42)`.
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 512,
        kv_cache_budget_bytes: 32 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    let mut sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        KvCacheManager::new(geom),
        Arc::new(MetricsRegistry::new()),
    );
    let (tx1, _rx1) = mpsc::unbounded_channel();
    let (tx2, _rx2) = mpsc::unbounded_channel();
    let (tx3, _rx3) = mpsc::unbounded_channel();
    let s1 = sched
        .enqueue(
            GenerateRequest {
                request_id: "unseeded-1".to_owned(),
                prompt_tokens: vec![5, 6],
                temperature: 1.0,
                seed: None,
                ..GenerateRequest::default()
            },
            tx1,
        )
        .unwrap();
    let s2 = sched
        .enqueue(
            GenerateRequest {
                request_id: "unseeded-2".to_owned(),
                prompt_tokens: vec![5, 6],
                temperature: 1.0,
                seed: None,
                ..GenerateRequest::default()
            },
            tx2,
        )
        .unwrap();
    let s3 = sched
        .enqueue(
            GenerateRequest {
                request_id: "seeded-42".to_owned(),
                prompt_tokens: vec![5, 6],
                temperature: 1.0,
                seed: Some(42),
                ..GenerateRequest::default()
            },
            tx3,
        )
        .unwrap();
    sched.admit_waiting();
    let seed1 = sched.running_seq(s1).unwrap().req.seed.expect("materialized seed");
    let seed2 = sched.running_seq(s2).unwrap().req.seed.expect("materialized seed");
    let seed3 = sched.running_seq(s3).unwrap().req.seed.expect("explicit seed");
    assert_ne!(seed1, seed2);
    assert_eq!(seed3, 42);

}

#[test]
fn pr1252_engine_cleans_filter_and_decoder_when_decode_verify_fails_seq() {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 512,
        kv_cache_budget_bytes: 16 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        128,
        0,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let pipeline = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        Arc::new(MockExl3Kernels::default()),
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, false),
    )
    .unwrap();
    let mut geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    // Strictly 2 physical blocks (`2 * 64` tokens total) so `s1` fails KV expansion on decode step 2
    // while `s2` completes cleanly inside its own block.
    geom.num_blocks = 2;
    let metrics = Arc::new(MetricsRegistry::new());
    let scheduler = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        KvCacheManager::new(geom),
        Arc::clone(&metrics),
    );
    let mut engine = Dsv4Engine::new(
        pipeline,
        None,
        scheduler,
        Arc::new(LocalTpChannel),
        Arc::new(MockTokenizer::new()),
        Arc::new(MockLogitsModel::new(model.vocab_size, vec![7, 8, 9, 10, 11])),
        metrics,
    );

    let (tx1, mut rx1) = mpsc::unbounded_channel();
    let (tx2, mut rx2) = mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "oom-decode-1".to_owned(),
                prompt_tokens: (10..73u32).collect(), // 63 tokens -> fills block 0
                max_tokens: 6,
                ignore_eos: true,
                ..GenerateRequest::default()
            },
            tx1,
        )
        .unwrap();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "survive-decode-2".to_owned(),
                prompt_tokens: vec![20, 21, 22, 23], // 4 tokens -> block 1
                max_tokens: 4,
                ignore_eos: true,
                ..GenerateRequest::default()
            },
            tx2,
        )
        .unwrap();
    assert_eq!(engine.thinking_filters_len(), 2);
    assert_eq!(engine.token_decoders_len(), 2);

    // Step 1: prefill s1 (len -> 64), Step 2: prefill s2 (len -> 5), Step 3: decode both (s1 len -> 65, s2 len -> 6).
    for _ in 0..3 {
        assert!(engine.step_once().unwrap().is_some());
    }
    assert_eq!(engine.thinking_filters_len(), 2);
    assert_eq!(engine.token_decoders_len(), 2);

    // Step 4: `prepare_next_step()` fails `s1` internally (`need_tokens = 65` exceeds 2-block pool)
    // and `step_once()` must immediately drain `dropped_seq_ids` so neither map leaks `s1`.
    let step4 = engine.step_once().unwrap().expect("s2 must continue decoding");
    assert_eq!(step4.plan.kind, StepKind::DecodeVerify);
    assert_eq!(step4.plan.entries.len(), 1);
    assert_eq!(engine.thinking_filters_len(), 1);
    assert_eq!(engine.token_decoders_len(), 1);

    let mut s1_saw_capacity_err = false;
    while let Ok(item) = rx1.try_recv() {
        if matches!(item, Err(dsv4_core::EngineError::Capacity(_))) {
            s1_saw_capacity_err = true;
        }
    }
    assert!(s1_saw_capacity_err, "failed sequence s1 must receive Capacity error");

    // Finish remaining steps for `s2` -> both maps return to 0 with no leftover dropped IDs.
    while engine.step_once().unwrap().is_some() {}
    assert_eq!(engine.thinking_filters_len(), 0);
    assert_eq!(engine.token_decoders_len(), 0);
    assert!(engine.scheduler_mut().drain_dropped_seq_ids().is_empty());

    let mut s2_tokens = 0usize;
    while let Ok(Ok(_)) = rx2.try_recv() {
        s2_tokens += 1;
    }
    assert_eq!(s2_tokens, 4);
}

#[test]
fn v4_flash_batched_prefill_and_aux_max_rows() {
    let mut v4_model = sample_v4_flash_model_config(4);
    v4_model.model_type = Some("deepseek_v4".to_owned());

    let engine_cfg = EngineConfig {
        model_dir: PathBuf::from("mock-v4-flash"),
        max_model_len: 32_768,
        max_num_seqs: 8,
        kv_cache_budget_bytes: 2 * 1024 * 1024 * 1024,
        ..EngineConfig::default()
    };
    let arena = ScratchArena::plan_with_verify_cap(
        &v4_model,
        &engine_cfg,
        4096,
        7,
        Some(24),
        DevicePtr::NULL,
    )
    .expect("v4 flash arena");
    assert_eq!(arena.dims.aux_max_rows, 1024);

    let metrics = Arc::new(MetricsRegistry::new());
    let kv = KvCacheManager::from_configs(&v4_model, &engine_cfg).unwrap();
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 7);
    sched_cfg.batch_prefill_enabled = true;
    sched_cfg.decode_yield_prefill_chunk_size = 2048;
    let mut sched = Scheduler::new(sched_cfg, kv, Arc::clone(&metrics));

    // Seed 1 actively decoding sequence so `has_active_decode == true`.
    let (tx_dec, _rx_dec) = mpsc::unbounded_channel();
    let id_dec = sched
        .enqueue(
            mock_generate_request("active-dec", vec![10; 2048], 16),
            tx_dec,
        )
        .unwrap();
    let p_dec = sched.prepare_next_step().unwrap();
    assert_eq!(p_dec.entries.len(), 1);
    sched.running_seq_mut(id_dec).unwrap().prefill_cursor = 2048;

    // Enqueue 4 simultaneous 2048-token requests while `id_dec` is decoding ->
    // after yield, they must pack 2x2048 per 4096-token step (2 batched prefill steps)!
    let mut rxs = Vec::new();
    for i in 0..4 {
        let (tx, rx) = mpsc::unbounded_channel();
        rxs.push(rx);
        sched
            .enqueue(
                mock_generate_request(format!("batch-{i}"), vec![20 + i as u32; 2048], 16),
                tx,
            )
            .unwrap();
    }

    let p_b1 = sched.prepare_next_step().unwrap();
    assert_eq!(p_b1.kind, StepKind::PrefillChunk);
    assert_eq!(p_b1.entries.len(), 4);
    assert_eq!(p_b1.total_active_tokens(), 4096);
    assert!(p_b1.entries.iter().all(|e| e.token_ids.len() == 1024 && !e.is_prefill_final));
    for e in &p_b1.entries {
        sched.running_seq_mut(e.seq_id).unwrap().prefill_cursor = 1024;
    }

    let p_b2 = sched.prepare_next_step().unwrap();
    assert_eq!(p_b2.kind, StepKind::PrefillChunk);
    assert_eq!(p_b2.entries.len(), 4);
    assert_eq!(p_b2.total_active_tokens(), 4096);
    assert!(p_b2.entries.iter().all(|e| e.token_ids.len() == 1024 && e.is_prefill_final));
    for e in &p_b2.entries {
        sched.running_seq_mut(e.seq_id).unwrap().prefill_cursor = 2048;
    }

    // `prompt_logprobs` must stay single-entry.
    let (tx_lp, _rx_lp) = mpsc::unbounded_channel();
    let id_lp = sched
        .enqueue(
            GenerateRequest {
                request_id: "lp".to_owned(),
                prompt_tokens: vec![99; 256],
                max_tokens: 4,
                prompt_logprobs: Some(5),
                ..GenerateRequest::default()
            },
            tx_lp,
        )
        .unwrap();
    let p_lp = sched.prepare_next_step().unwrap();
    assert_eq!(p_lp.kind, StepKind::PrefillChunk);
    assert_eq!(p_lp.entries.len(), 1);
    assert_eq!(p_lp.entries[0].seq_id, id_lp);
}

#[test]
fn v4_flash_fair_share_batched_prefill_allocations() {
    let mut model = sample_v4_flash_model_config(4);
    model.model_type = Some("deepseek_v4".to_owned());
    model.compress_ratios = vec![128; 4];
    model.kv_source_layer_ids = vec![0];

    let engine_cfg = EngineConfig {
        model_dir: PathBuf::from("mock-v4-flash"),
        max_model_len: 8192,
        max_num_seqs: 8,
        kv_cache_budget_bytes: 2 * 1024 * 1024 * 1024,
        ..EngineConfig::default()
    };

    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 0);
    sched_cfg.batch_prefill_enabled = true;
    sched_cfg.prefill_chunk_size = 4096;

    // 1) 8 x 2048 -> 512 x 8 per step across 4 steps
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched = Scheduler::new(sched_cfg.clone(), kv, metrics);
    let mut _rxs = Vec::new();
    for i in 0..8 {
        let (tx, rx) = mpsc::unbounded_channel();
        _rxs.push(rx);
        sched
            .enqueue(
                mock_generate_request(format!("s8-{i}"), vec![30 + i as u32; 2048], 8),
                tx,
            )
            .unwrap();
    }
    for step in 0..4 {
        let p = sched.prepare_next_step().unwrap();
        assert_eq!(p.kind, StepKind::PrefillChunk);
        assert_eq!(p.entries.len(), 8);
        assert_eq!(p.total_active_tokens(), 4096);
        for e in &p.entries {
            assert_eq!(e.token_ids.len(), 512);
            assert_eq!(e.is_prefill_final, step == 3);
            sched.running_seq_mut(e.seq_id).unwrap().prefill_cursor += e.token_ids.len();
        }
    }

    // 2) Mixed [200, 4096] -> short prompt gets full 200 in step 1, long gets 3896
    let kv2 = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let metrics2 = Arc::new(MetricsRegistry::new());
    let mut sched2 = Scheduler::new(sched_cfg, kv2, metrics2);
    let (tx_l, _rx_l) = mpsc::unbounded_channel();
    let id_l = sched2
        .enqueue(
            mock_generate_request("long", vec![11; 4096], 8),
            tx_l,
        )
        .unwrap();
    let (tx_s, _rx_s) = mpsc::unbounded_channel();
    let id_s = sched2
        .enqueue(
            mock_generate_request("short", vec![22; 200], 8),
            tx_s,
        )
        .unwrap();
    let pm = sched2.prepare_next_step().unwrap();
    assert_eq!(pm.entries.len(), 2);
    let e_s = pm.entries.iter().find(|e| e.seq_id == id_s).unwrap();
    let e_l = pm.entries.iter().find(|e| e.seq_id == id_l).unwrap();
    assert_eq!(e_s.token_ids.len(), 200);
    assert!(e_s.is_prefill_final);
    assert_eq!(e_l.token_ids.len(), 3896);
    assert!(!e_l.is_prefill_final);
}
