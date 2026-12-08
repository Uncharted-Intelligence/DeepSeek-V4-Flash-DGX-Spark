// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn dspark_confgate_cap_fused_reduce_and_padding_mask() {
    // 1. Fused single-pass reduction matches exact 2-pass FP64 math.
    let row = vec![-2.5f32, 0.25, 4.75, 1.5, f32::NEG_INFINITY, 4.75];
    let red = fused_markov_step_reduce(&row).unwrap();
    assert_eq!(red.argmax_id, 2); // lowest index tie-break
    let m = 4.75f64;
    let sum_exp = (-2.5 - m).exp() + (0.25 - m).exp() + 1.0 + (1.5 - m).exp() + 1.0;
    let exact_lse = (m + sum_exp.ln()) as f32;
    assert!((red.logsumexp - exact_lse).abs() < 1e-5);
    assert!((red.log_q_max - (4.75 - exact_lse)).abs() < 1e-5);

    // 2. ConfGate cap calculation across confidence regimes.
    let gate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    assert_eq!(gate.compute_cap(&[-0.01, -0.01, -0.01, -0.01, -0.01]), 5);
    assert_eq!(gate.compute_cap(&[-4.0, -4.0, -4.0, -4.0, -4.0]), 0);
    let mid_cap = gate.compute_cap(&[-0.02, -0.02, -3.5, -4.0, -4.0]);
    assert_eq!(mid_cap, 2);

    let fixed = ConfGateConfig {
        mode: ConfGateMode::Fixed(3),
        ..gate.clone()
    };
    assert_eq!(fixed.compute_cap(&[-4.0; 5]), 3);

    // 3. Padding masks: batch-1 vs multi-req lossless (including mixed 0-draft + 5-draft!) vs opt-in `per_req_verify_cap`.
    let (mask1, caps1) = build_verify_padding_mask(&[2], &[5], 5, 8, false);
    assert_eq!(caps1, vec![2]);
    assert_eq!(mask1, vec![0, 0, 0, 1, 1, 1, 1, 1]);

    let (mask2_lossless, caps2_lossless) = build_verify_padding_mask(&[2, 4], &[5, 5], 5, 12, false);
    assert_eq!(caps2_lossless, vec![5, 5]);
    assert_eq!(mask2_lossless, vec![0; 12]);

    // Mixed multi-req batch: seq 0 has 0 drafts (just finished prefill), seq 1 has 5 drafts.
    // Even with lossless `per_req_verify_cap=false`, seq 0's 5 fake filler rows MUST be masked!
    let (mask_mixed, caps_mixed) = build_verify_padding_mask(&[0, 2], &[0, 5], 5, 12, false);
    assert_eq!(caps_mixed, vec![0, 5]);
    assert_eq!(
        mask_mixed,
        vec![
            0, 1, 1, 1, 1, 1, // seq 0: row 0 live, rows 1..6 masked
            0, 0, 0, 0, 0, 0, // seq 1: all 6 rows live
        ]
    );

    let (mask2_optin, caps2_optin) = build_verify_padding_mask(&[2, 4], &[5, 5], 5, 12, true);
    assert_eq!(caps2_optin, vec![2, 4]);
    assert_eq!(
        mask2_optin,
        vec![
            0, 0, 0, 1, 1, 1, // req 0 physical rows 0..6
            0, 0, 0, 0, 0, 1, // req 1 physical rows 6..12
        ]
    );

    // 4. DSpark 3-layer drafter execution & side-stream Markov step 0 + TP cap all-gather.
    let model = sample_v4_flash_model_config(4);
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
        24,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let mut runner = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine, true);
    let drafter = DsparkDrafter::new(
        model,
        engine,
        gate,
        weights,
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &runner,
    )
    .unwrap();

    let report = drafter.run_draft_step(&mut runner, 1, true).unwrap();
    assert_eq!(report.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 5 });
    assert!(report.markov_step0_overlapped);
    assert!(report.cap_broadcasted);
    assert!(runner.is_captured(GraphKind::DraftStep, 5));
    // Verify side_stream (stream=2) ran Markov step 0 concurrently, 3-layer drafter used
    // batched 4-group FP8 `wo_a` (`fp8_batched_calls`), plain non-YaRN `inv_rope_with_ratio(..., cr=0)`,
    // MTP-0 entry + 3x fused `rms_norm_split_pair(q_norm, kv_norm)` = 4 rms_norm launches, and 6 mhc_compute_mixes (ZERO after MTP-2).
    assert_eq!(exl3.fp8_batched_calls.load(Ordering::Relaxed), 3);
    assert_eq!(exl3.rms_norm_calls.load(Ordering::Relaxed), 8);
    assert_eq!(exl3.mhc_post_update_calls.load(Ordering::Relaxed), 6);
    {
        let calls = exl3.calls.lock().unwrap();
        assert!(calls.iter().any(|c| c.starts_with("bf16_row_gemv(stream=2,")));
        assert_eq!(
            calls
                .iter()
                .filter(|c| c.starts_with("mhc_compute_mixes("))
                .count(),
            6
        );
    }
    assert_eq!(
        attn.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.starts_with("inv_rope_with_ratio(") && c.contains("cr=0,"))
            .count(),
        3
    );
    // Verify TP2 cap broadcast issued `all_gather_bytes`.
    assert_eq!(comm.all_gathers.load(Ordering::Relaxed), 1);

    // Multi-request draft step (`num_reqs = 2`) keys on `GraphKind::DraftStepShape { num_reqs: 2 }`
    // so distinct request counts never alias inside a shared row bucket.
    let report2 = drafter.run_draft_step(&mut runner, 2, true).unwrap();
    assert_eq!(report2.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 12 });
    assert!(runner.is_captured(GraphKind::DraftStepShape { num_reqs: 2 }, 12));
}

#[test]
fn dspark_rejection_sampling_greedy_and_stochastic_exactness() {
    // 1. Greedy exactness across every verify cap 0..=5.
    let make_row = |winner: usize| {
        let mut r = vec![-2.0f32; 8];
        r[winner] = 5.0;
        r
    };
    let r0 = make_row(2);
    let r1 = make_row(4);
    let r2 = make_row(6);
    let r3 = make_row(1);
    let r4 = make_row(3);
    let r5 = make_row(7);
    let rows: Vec<&[f32]> = vec![&r0, &r1, &r2, &r3, &r4, &r5];

    // All 5 drafts match -> 5 accepted + bonus token 7 = 6 tokens!
    let all_ok = rejection_sample_greedy(&rows, &[2, 4, 6, 1, 3], 5).unwrap();
    assert_eq!(all_ok.emitted_tokens, vec![2, 4, 6, 1, 3, 7]);
    assert_eq!(all_ok.accepted_drafts, 5);
    assert_eq!(all_ok.verified_drafts, 5);

    // Mismatch at draft index 2 (draft says 5, target says 6) -> emit [2, 4, 6], stop!
    let mid_rej = rejection_sample_greedy(&rows, &[2, 4, 5, 1, 3], 5).unwrap();
    assert_eq!(mid_rej.emitted_tokens, vec![2, 4, 6]);
    assert_eq!(mid_rej.accepted_drafts, 2);

    // Cap = 2 on matching prefix -> emits [2, 4] + bonus from row 2 (6) = identical prefix!
    let capped = rejection_sample_greedy(&rows, &[2, 4, 6, 1, 3], 2).unwrap();
    assert_eq!(capped.emitted_tokens, vec![2, 4, 6]);
    assert_eq!(capped.accepted_drafts, 2);
    assert_eq!(capped.verified_drafts, 2);

    // Cap = 0 -> emits only row 0 target token (2).
    let cap0 = rejection_sample_greedy(&rows, &[9, 9, 9, 9, 9], 0).unwrap();
    assert_eq!(cap0.emitted_tokens, vec![2]);
    assert_eq!(cap0.accepted_drafts, 0);
    assert_eq!(cap0.verified_drafts, 0);

    // Metrics accounting check (exact emitted count after EOS/max_tokens truncation).
    let metrics = MetricsRegistry::new();
    record_spec_decode_metrics(&metrics, &mid_rej, 2);
    assert_eq!(metrics.spec_decode_num_drafts_total.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.spec_decode_num_draft_tokens_total.load(Ordering::Relaxed), 5);
    assert_eq!(metrics.spec_decode_num_accepted_tokens_total.load(Ordering::Relaxed), 2);
    assert_eq!(metrics.generation_tokens_total.load(Ordering::Relaxed), 2);

    // 2. Stochastic exactness: empirical distribution of first emitted token equals target `p`
    //    even when draft distribution `q` is heavily mismatched!
    let p_logits = [2.0f32, 1.2, 0.4, -0.3];
    let q_logits = [-0.5f32, 2.4, 1.5, 0.1]; // strongly skewed away from p
    let p_probs = dsv4_model::drafter::softmax_with_temperature(&p_logits, 1.0).unwrap();
    let q_probs = dsv4_model::drafter::softmax_with_temperature(&q_logits, 1.0).unwrap();

    let trials = 25_000usize;
    let mut counts = [0usize; 4];
    for t in 0..trials {
        let mut draft_rng = dsv4_model::StepRng::new(777, t, 0xD2AF7);
        let d0 = dsv4_model::drafter::sample_categorical(&q_probs, draft_rng.next_f64());
        let res = rejection_sample_stochastic(
            &[&p_logits[..], &p_logits[..]],
            &[&q_logits[..]],
            &[d0],
            1,
            1.0,
            42,
            t,
        )
        .unwrap();
        counts[res.emitted_tokens[0] as usize] += 1;
    }

    for (v, &expected_p) in p_probs.iter().enumerate() {
        let empirical = counts[v] as f64 / trials as f64;
        assert!(
            (empirical - expected_p).abs() < 0.012,
            "token {v}: empirical={empirical:.4} vs exact target p={expected_p:.4}"
        );
    }
}

#[test]
fn drafter_fails_loudly_on_missing_expert_config() {
    let mut model = sample_v4_flash_model_config(4);
    model.dspark_n_routed_experts = 0;
    assert!(ModelWeights::synthetic_for_config(&model, 1).is_err());
}

#[test]
fn dspark_aux_taps_entry_stream_and_explicit_target_ids() {
    let model = sample_v4_flash_model_config(40);
    let engine = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 4096,
        ..mock_engine_config(2, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine,
        64,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0));
    let graph_ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &engine, false);

    // Explicit `dspark_target_layer_ids = [37, 38, 39]` taps post-FFN of `[36, 37, 38]`.
    let pipe_std = Dsv4Pipeline::new(
        model.clone(),
        engine.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm) as Arc<dyn CommBackend>,
        runner,
    )
    .unwrap()
    .with_dspark_target_layer_ids(&[35, 36, 37])
    .unwrap();
    assert_eq!(pipe_std.aux_tap_layer_ids(), [35, 36, 37]);

    // V4 Flash (`model_type = "deepseek_v4"`, 43 layers) taps post-FFN of `[40, 41, 42]` directly.
    let mut v4_model = sample_v4_flash_model_config(43);
    v4_model.model_type = Some("deepseek_v4".to_owned());
    v4_model.hidden_size = 4096;
    let v4_weights = Arc::new(ModelWeights::synthetic_for_config(&v4_model, 1).unwrap());
    let v4_arena =
        ScratchArena::plan(&v4_model, &engine, 8, 5, DevicePtr(0x3000_0000))
            .unwrap();
    let v4_runner = CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &engine, false);
    let v4_pipe = Dsv4Pipeline::new(
        v4_model.clone(),
        engine.clone(),
        Arc::clone(&v4_weights),
        v4_arena.clone(),
        Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
        Arc::clone(&attn) as Arc<dyn AttentionKernels>,
        Arc::clone(&comm) as Arc<dyn CommBackend>,
        v4_runner,
    )
    .unwrap()
    .with_dspark_target_layer_ids(&[40, 41, 42])
    .unwrap();
    assert_eq!(v4_pipe.aux_tap_layer_ids(), [40, 41, 42]);

    // V4 Flash TP=2 drafter executes exact unshifted mHC transitions:
    // 6 `mhc_compute_mixes` (no duplicate MTP-0/MTP-1 mixes), 6 fused `all_reduce_mhc_post_update`
    // (`fused_ar_mhc_calls == 6`, 0 piggyback calls), and 1 `mhc_head_collapse` at MTP-2 exit.
    let v4_tp2_engine = EngineConfig {
        tp_size: 2,
        tp_rank: 0,
        ..engine.clone()
    };
    let v4_tp2_weights = Arc::new(ModelWeights::synthetic_for_config(&v4_model, 2).unwrap());
    let v4_tp2_arena = ScratchArena::plan(
        &v4_model,
        &v4_tp2_engine,
        24,
        5,
        DevicePtr(0x4000_0000),
    )
    .unwrap();
    let v4_exl3 = Arc::new(MockExl3Kernels::default());
    let mut v4_comm_raw = MockComm::new(2, 0);
    v4_comm_raw.enable_fused_ar_mhc = true;
    let v4_comm = Arc::new(v4_comm_raw);
    let mut v4_draft_runner =
        CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &v4_tp2_engine, false);
    let v4_drafter = DsparkDrafter::new(
        v4_model,
        v4_tp2_engine,
        ConfGateConfig::default_v4_flash(true, 5).unwrap(),
        v4_tp2_weights,
        v4_tp2_arena,
        Arc::clone(&v4_exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&v4_comm) as _,
        &v4_draft_runner,
    )
    .unwrap();
    v4_drafter.run_draft_step(&mut v4_draft_runner, 1, false).unwrap();
    let v4_calls = v4_exl3.calls.lock().unwrap();
    assert_eq!(
        v4_calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes("))
            .count(),
        6,
        "V4 Flash 3-layer drafter must compute mHC mixes exact 6 times (no double-swap)"
    );
    assert_eq!(
        v4_calls
            .iter()
            .filter(|c| c.starts_with("mhc_head_collapse("))
            .count(),
        1,
        "V4 Flash drafter must call mhc_head_collapse once at MTP-2 exit"
    );
    assert_eq!(v4_comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 6);
    assert_eq!(v4_comm.fused_ar_mhc_piggyback_calls.load(Ordering::Relaxed), 0);

    // Invalid target IDs (40 >= 40; wrong count) are rejected.
    for bad in [&[37usize, 38, 40][..], &[37, 38][..]] {
        let runner_bad = CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &engine, false);
        let pipe_bad = Dsv4Pipeline::new(
            model.clone(),
            engine.clone(),
            Arc::clone(&weights),
            arena.clone(),
            Arc::clone(&exl3) as Arc<dyn Exl3Kernels>,
            Arc::clone(&attn) as Arc<dyn AttentionKernels>,
            Arc::clone(&comm) as Arc<dyn CommBackend>,
            runner_bad,
        )
        .unwrap();
        assert!(
            pipe_bad.with_dspark_target_layer_ids(bad).is_err(),
            "expected error for invalid dspark_target_layer_ids {bad:?}"
        );
    }

    // Custom explicit target IDs `[20, 30, 39]` tap post-FFN of `[19, 29, 38]` (after 20, 30, 39 MoE layers).
    let exl3_custom = Arc::new(MockExl3Kernels::default());
    let runner_custom = CudaGraphRunner::new(Arc::clone(&graph_ops) as _, &engine, false);
    let mut pipe_custom = Dsv4Pipeline::new(
        model,
        engine,
        weights,
        arena,
        Arc::clone(&exl3_custom) as Arc<dyn Exl3Kernels>,
        attn as Arc<dyn AttentionKernels>,
        comm as Arc<dyn CommBackend>,
        runner_custom,
    )
    .unwrap()
    .with_dspark_target_layer_ids(&[20, 30, 39])
    .unwrap();
    assert_eq!(pipe_custom.aux_tap_layer_ids(), [20, 30, 39]);

    let step = ForwardStepInput {
        token_ids: vec![42],
        positions: vec![0],
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0],
        use_rank_local_argmax: true,
        overlap_drafter_context: true,
        allow_cuda_graph: false,
    };
    pipe_custom.forward_step(&step).unwrap();

    let calls = exl3_custom.calls.lock().unwrap();
    let mut moe_seen = 0usize;
    let mut tap_moes = Vec::new();
    for c in calls.iter() {
        if c.starts_with("moe_prep_and_grouped_pipe_v4(") {
            moe_seen += 1;
        } else if c.starts_with("mhc_stream_mean_pack(") {
            tap_moes.push((c.clone(), moe_seen));
        }
    }
    assert_eq!(moe_seen, 40);
    assert_eq!(tap_moes.len(), 3);
    assert_eq!(tap_moes[0].1, 21);
    assert_eq!(tap_moes[1].1, 31);
    assert_eq!(tap_moes[2].1, 40);
}

#[test]
fn batch_aware_confgate_joint_optimization_and_lossy_audit_guards() {
    let gate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    assert_eq!(gate.cost, &dsv4_model::DEFAULT_V4_FLASH_TP2_COST_MS[..6]);
    assert_eq!(
        ConfGateConfig::default_v4_flash(true, 7).unwrap().cost,
        dsv4_model::DEFAULT_V4_FLASH_TP2_COST_MS
    );
    assert!((gate.multi_row_scale - dsv4_model::DEFAULT_DSV4_MULTI_ROW_SCALE).abs() < 1e-6);

    // 1. Batch-1 `compute_batch_caps` delegates identically to `compute_cap`.
    let high = [-0.01f32, -0.01, -0.01, -0.01, -0.01];
    let mid = [-0.25f32, -0.60, -1.20, -1.80, -2.50];
    let low = [-2.5f32, -3.0, -3.5, -4.0, -4.5];
    for lq in [&high[..], &mid[..], &low[..]] {
        assert_eq!(gate.compute_batch_caps(&[lq]), vec![gate.compute_cap(lq)]);
    }

    // 2. B=4 all high-confidence code keeps full `[5, 5, 5, 5]`.
    assert_eq!(
        gate.compute_batch_caps(&[&high, &high, &high, &high]),
        vec![5, 5, 5, 5]
    );
    // 3. B=4 all low-confidence prose prunes to `[0, 0, 0, 0]`.
    assert_eq!(
        gate.compute_batch_caps(&[&low, &low, &low, &low]),
        vec![0, 0, 0, 0]
    );
    // 4. B=4 medium-confidence prose prunes MORE aggressively than 4x batch-1 (steeper B=4 slope!).
    let b1_mid = gate.compute_cap(&mid);
    let b4_mid = gate.compute_batch_caps(&[&mid, &mid, &mid, &mid]);
    assert!(
        b4_mid.iter().sum::<usize>() < 4 * 5,
        "B=4 medium prose must prune tail rows, got {b4_mid:?}"
    );
    assert!(
        b4_mid.iter().all(|&c| c <= b1_mid),
        "B=4 steeper marginal slope must not exceed batch-1 cap {b1_mid}, got {b4_mid:?}"
    );
    // 5. B=4 mixed (1 code + 3 low-conf prose): bucket-cliff-aware ConfGate prunes all 3 prose
    //    streams to 0 and stops code at 4 (`4 + 4 = 8` exact `RX=8` bucket edge, avoiding the
    //    `8 -> 12` `RX=16` cliff for 1 marginal row), while `[high, high, low, low]` keeps both code
    //    streams high (`>= 4`) and prunes both low streams to `0`.
    let mixed = gate.compute_batch_caps(&[&high, &low, &low, &low]);
    assert_eq!(mixed, vec![4, 0, 0, 0]);
    let mixed2 = gate.compute_batch_caps(&[&high, &high, &low, &low]);
    assert!(mixed2[0] >= 4 && mixed2[1] >= 4 && mixed2[2] == 0 && mixed2[3] == 0);

    // 6. `multi_row_scale` monotonicity & validation.
    let mut steep = gate.clone();
    steep.multi_row_scale = 2.0;
    let b4_steep = steep.compute_batch_caps(&[&mid, &mid, &mid, &mid]);
    assert!(b4_steep.iter().sum::<usize>() <= b4_mid.iter().sum::<usize>());
    steep.multi_row_scale = 0.0;
    assert!(steep.validate().is_err());

    // 7. `Off` and `Fixed(k)` modes bypass joint optimization identically across B=4.
    let off = ConfGateConfig::default_v4_flash(false, 5).unwrap();
    assert_eq!(off.compute_batch_caps(&[&low, &low, &low, &low]), vec![5, 5, 5, 5]);
    let fixed2 = ConfGateConfig {
        mode: ConfGateMode::Fixed(2),
        ..gate.clone()
    };
    assert_eq!(
        fixed2.compute_batch_caps(&[&high, &low, &mid, &high]),
        vec![2, 2, 2, 2]
    );

    // 8. `LiveEngineOptions` validates active `LossyFlags` and non-positive `confgate_multi_scale`.
    let mut cfg = mock_engine_config(1, 0);
    cfg.lossy.wide_down_tile = true;
    cfg.lossy.union_top5 = true;
    cfg.lossy.per_req_verify_cap = true;
    let mut opts = dsv4_model::LiveEngineOptions::new(cfg.clone());
    opts.confgate_multi_scale = Some(1.25);
    opts.validate().unwrap();

    opts.confgate_multi_scale = Some(0.0);
    assert!(opts.validate().is_err());

    let model = sample_v4_flash_model_config(4);
    let _arena = ScratchArena::plan(
        &model,
        &EngineConfig::default(),
        128,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
}

#[test]
fn wave1_persistent_markov_walk_and_fused_mla_inv_rope_wiring() {
    use std::sync::atomic::AtomicU64;
    use dsv4_model::{
        DraftProposal, DraftSeqInput, LiveGpuBridge, StepPlan, StepSeqEntry, TpControlChannel,
    };

    // Counting TP channel that panics/records if redundant TCP `broadcast_caps` is called.
    struct CountingTpChannel {
        caps_bcasts: AtomicU64,
    }
    impl TpControlChannel for CountingTpChannel {
        fn tp_size(&self) -> usize {
            2
        }
        fn tp_rank(&self) -> usize {
            0
        }
        fn broadcast_step_plan(&self, plan: Option<&StepPlan>) -> dsv4_core::Result<Option<StepPlan>> {
            Ok(plan.cloned())
        }
        fn broadcast_caps(&self, local_caps: &[i32]) -> dsv4_core::Result<(Vec<i32>, u64)> {
            self.caps_bcasts.fetch_add(1, Ordering::Relaxed);
            Ok((local_caps.to_vec(), 0))
        }
    }

    struct StubPersistentBridge {
        persistent_calls: AtomicU64,
        fallback_calls: AtomicU64,
    }
    impl LiveGpuBridge for StubPersistentBridge {
        fn stage_forward_inputs(&self, _plan: &StepPlan, _bucket_rows: usize) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn execute_cow_copies(&self, _copies: &[(u32, u32, usize)]) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn read_target_argmax_slice(&self, _start_row: usize, count: usize) -> dsv4_core::Result<Vec<u32>> {
            Ok(vec![42u32; count])
        }
        fn read_target_logits_slice(
            &self,
            _start_row: usize,
            count: usize,
            _lm_head_rows: usize,
            _all_gathered: bool,
        ) -> dsv4_core::Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.0; 64]; count])
        }
        fn stage_draft_inputs(
            &self,
            _draft_entries: &[DraftSeqInput],
            _bucket_rows: usize,
            _mask_token_id: u32,
            _n_spec: usize,
        ) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn finish_draft_proposals(
            &self,
            draft_entries: &[DraftSeqInput],
            n_spec: usize,
            _confgate: &ConfGateConfig,
        ) -> dsv4_core::Result<Vec<(DraftProposal, i32)>> {
            self.fallback_calls.fetch_add(1, Ordering::Relaxed);
            Ok(draft_entries
                .iter()
                .map(|_| {
                    (
                        DraftProposal {
                            draft_tokens: vec![42; n_spec],
                            draft_logits: Vec::new(),
                            log_q_max: vec![-0.01; n_spec],
                        },
                        n_spec as i32,
                    )
                })
                .collect())
        }
        fn finish_persistent_draft_proposals(
            &self,
            draft_entries: &[DraftSeqInput],
            max_n_spec: usize,
            confgate: &ConfGateConfig,
            max_verify_rows: usize,
        ) -> dsv4_core::Result<Vec<(DraftProposal, i32)>> {
            self.persistent_calls.fetch_add(1, Ordering::Relaxed);
            let props: Vec<DraftProposal> = draft_entries
                .iter()
                .map(|e| {
                    let w = if e.draft_width > 0 {
                        e.draft_width.min(max_n_spec)
                    } else {
                        max_n_spec
                    };
                    DraftProposal {
                        draft_tokens: vec![42; w],
                        draft_logits: Vec::new(),
                        log_q_max: vec![-0.01; w],
                    }
                })
                .collect();
            let refs: Vec<&[f32]> = props.iter().map(|p| p.log_q_max.as_slice()).collect();
            let caps = confgate.compute_batch_caps_budgeted(&refs, max_verify_rows);
            Ok(props.into_iter().zip(caps).map(|(p, c)| (p, c as i32)).collect())
        }
        fn on_prefill_final(
            &self,
            _entry: &StepSeqEntry,
            _last_block_hash: Option<u64>,
        ) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn synchronize(&self) -> dsv4_core::Result<()> {
            Ok(())
        }
    }

    let model = sample_v4_flash_model_config(40);
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.tp_size = 2;
    engine_cfg.max_num_seqs = 8;
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan_with_verify_cap(
        &model,
        &engine_cfg,
        24,
        5,
        Some(24),
        DevicePtr(0x10_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(2, 0).with_markov_walk(true));
    let ops = Arc::new(MockCudaGraphOps::default());
    let graph_runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);

    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        graph_runner,
    )
    .unwrap();

    // 1. Backbone uses fused `sparse_mla_decode_with_inv_rope` across all 40 layers.
    let step1 = ForwardStepInput {
        token_ids: vec![7],
        positions: vec![0],
        padding_mask: vec![0],
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        allow_cuda_graph: true,
        overlap_drafter_context: true,
        use_rank_local_argmax: true,
    };
    let _ = pipe.forward_step(&step1).unwrap();
    assert_eq!(
        attn.fused_mla_inv_rope_calls.load(Ordering::Relaxed),
        40,
        "all 40 backbone layers must route through sparse_mla_decode_with_inv_rope"
    );

    // 2. Drafter uses fused `sparse_mla_decode_with_inv_rope` (3 layers) + single-launch
    //    `comm.markov_walk_greedy` inside captured DraftStep graph (uniform & ragged `EdgeAgent`).
    attn.fused_mla_inv_rope_calls.store(0, Ordering::Relaxed);
    let cg = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    let drafter = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        cg,
        weights,
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        pipe.graph_runner(),
    )
    .unwrap()
    .with_defer_sequential_markov(true);

    let rep_uniform = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 1, 5, 5, false, true, 24, true)
        .unwrap();
    assert!(rep_uniform.used_persistent_markov);
    assert!(!rep_uniform.markov_step0_overlapped);
    assert_eq!(rep_uniform.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 5 });
    assert_eq!(attn.fused_mla_inv_rope_calls.load(Ordering::Relaxed), 3);
    assert_eq!(comm.markov_walk_calls.load(Ordering::Relaxed), 1);
    let args_u = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert_eq!(args_u.base_logits_bf16, arena.draft.base_logits);
    assert!(
        args_u.step0_bias_bf16.is_null(),
        "persistent FP8 Markov walk must compute Step 0 inline from anchor_tokens_dev (NULL step0_bias_bf16)"
    );
    assert_eq!(args_u.anchor_tokens_dev, arena.draft.anchor_tokens);
    assert!(args_u.req_n_spec_dev.is_null());
    assert!(args_u.req_row_offsets_dev.is_null());
    assert_eq!(args_u.out_tokens_dev, arena.draft.out_tokens);
    assert_eq!(args_u.out_log_q_max_dev, arena.draft.out_log_q_max);
    assert_eq!(args_u.max_total_verify_rows, 24);

    // Replay uniform persistent graph without re-capturing.
    let rep_replay = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 1, 5, 5, false, true, 24, true)
        .unwrap();
    assert!(rep_replay.used_persistent_markov);
    assert_eq!(rep_replay.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: 5 });

    // Ragged `EdgeAgent` `B=8, sum(k_i)=16, max_k=3` passes non-null `req_n_spec_dev`/`req_row_offsets_dev`.
    let rep_ragged = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 8, 16, 3, true, true, 24, true)
        .unwrap();
    assert!(rep_ragged.used_persistent_markov);
    assert_eq!(rep_ragged.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 16 });
    let args_r = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert_eq!(args_r.num_reqs, 8);
    assert_eq!(args_r.max_n_spec, 3);
    assert_eq!(args_r.req_n_spec_dev, arena.draft.req_n_spec);
    assert_eq!(args_r.req_row_offsets_dev, arena.draft.req_row_offsets);

    // Regression: uniform `B=6, k=[2,2,2,2,2,2]` (`bucket=12, is_ragged=false`) and ragged
    // `B=6, k=[2,1,2,2,2,2]` (`bucket=12, is_ragged=true`) MUST NOT alias the same CUDA graph key!
    let rep_b6_u = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 6, 12, 2, false, true, 24, true)
        .unwrap();
    assert_eq!(rep_b6_u.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 12 });
    let args_b6_u = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert!(args_b6_u.req_n_spec_dev.is_null());
    assert!(args_b6_u.req_row_offsets_dev.is_null());

    let rep_b6_r = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 6, 11, 2, true, true, 24, true)
        .unwrap();
    assert_eq!(
        rep_b6_r.execution_mode,
        ExecutionMode::GraphCaptured { bucket_rows: 12 },
        "ragged B=6 must capture its own graph instead of replaying uniform NULL-offset graph"
    );
    let args_b6_r = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert_eq!(args_b6_r.req_n_spec_dev, arena.draft.req_n_spec);
    assert_eq!(args_b6_r.req_row_offsets_dev, arena.draft.req_row_offsets);

    // Subsequent ragged `B=6, sum=11, max_k=2` cleanly replays the ragged graph.
    let rep_b6_r2 = drafter
        .run_draft_step_configured(pipe.graph_runner_mut(), 6, 11, 2, true, true, 24, true)
        .unwrap();
    assert_eq!(rep_b6_r2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: 12 });

    // 3. Full `Dsv4Engine` step with live bridge + persistent Markov skips TCP `broadcast_caps`
    //    and triggers `warm_cache_async` on both `bonus_token` and drafted `d'_j`.
    let kv_cache = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 5);
    let scheduler = Scheduler::new(sched_cfg, kv_cache, Arc::clone(&metrics));
    let tp_chan = Arc::new(CountingTpChannel {
        caps_bcasts: AtomicU64::new(0),
    });
    let bridge = Arc::new(StubPersistentBridge {
        persistent_calls: AtomicU64::new(0),
        fallback_calls: AtomicU64::new(0),
    });
    let mut engine = Dsv4Engine::new(
        pipe,
        Some(drafter),
        scheduler,
        Arc::clone(&tp_chan) as _,
        Arc::new(MockTokenizer::new()),
        Arc::new(MockLogitsModel::new(model.vocab_size, vec![42])),
        metrics,
    )
    .with_live_bridge(Arc::clone(&bridge) as _);

    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "persistent-markov-1".to_owned(),
                prompt_tokens: vec![10, 11, 12, 13],
                max_tokens: 8,
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx,
        )
        .unwrap();
    let summary = engine.step_once().unwrap().unwrap();
    assert_eq!(summary.draft_reqs_executed, 1);
    assert_eq!(bridge.persistent_calls.load(Ordering::Relaxed), 1);
    assert_eq!(bridge.fallback_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        tp_chan.caps_bcasts.load(Ordering::Relaxed),
        0,
        "persistent GPU Markov must skip redundant TCP broadcast_caps"
    );
}

#[test]
fn wave1_edgeagent_b8_24row_packing_and_budget_clamp() {
    use dsv4_model::allocate_edgeagent_draft_widths;

    // 1. C1..C4 (`B <= 4`) keep full `k = 5` unchanged.
    for b in 1..=4 {
        let widths = allocate_edgeagent_draft_widths(&vec![0.7; b], 5, 24);
        assert_eq!(widths, vec![5; b], "B={b} must preserve full k=5");
    }

    // 2. `B = 8` mixed cohort (4 high-accept code + 4 low-accept prose) packs exact `[3,3,3,3, 1,1,1,1]`:
    //    `sum(k_i) = 16` (`M=16` DraftStep graph), `sum(1+k_i) = 24` (`M=24` DecodeVerify graph)!
    let widths_b8 = allocate_edgeagent_draft_widths(
        &[0.82, 0.82, 0.82, 0.82, 0.28, 0.28, 0.28, 0.28],
        5,
        24,
    );
    assert_eq!(widths_b8, vec![3, 3, 3, 3, 1, 1, 1, 1]);
    assert_eq!(widths_b8.iter().sum::<usize>(), 16);
    assert_eq!(widths_b8.iter().map(|&k| 1 + k).sum::<usize>(), 24);

    // 3. `ConfGateConfig::compute_batch_caps_budgeted` strictly enforces `sum(1+cap_r) <= 24`
    //    across `On`, `Off`, and `Fixed(5)` modes at `B = 8`.
    let high_conf = [-0.01f32; 5];
    let lqs: Vec<&[f32]> = vec![&high_conf[..]; 8];
    for mode in [ConfGateMode::On, ConfGateMode::Off, ConfGateMode::Fixed(5)] {
        let mut cg = ConfGateConfig::default_v4_flash(true, 5).unwrap();
        cg.mode = mode.clone();
        let caps = cg.compute_batch_caps_budgeted(&lqs, 24);
        assert_eq!(caps.len(), 8);
        let total_rows: usize = caps.iter().map(|&c| 1 + c).sum();
        assert!(
            total_rows <= 24,
            "mode={mode:?} overflowed 24-row graph budget: total_rows={total_rows}"
        );
    }

    // 4. `ScratchArena::plan_with_verify_cap(..., Some(24), ...)` bounds `draft_max_rows` to `24`
    //    even at `max_num_seqs = 8` (zero arena bloat vs `8 * 5 = 40`).
    let model = sample_v4_flash_model_config(4);
    let mut cfg = EngineConfig::default();
    cfg.max_num_seqs = 8;
    let arena_capped = ScratchArena::plan_with_verify_cap(
        &model,
        &cfg,
        64,
        5,
        Some(24),
        DevicePtr(0x1000),
    )
    .unwrap();
    assert_eq!(arena_capped.dims.draft_max_rows, 24);

    // 5. Scheduler with `max_num_seqs = 8, max_verify_rows = 24` runs 8 concurrent requests
    //    strictly inside `24`-row CUDA graphs (`total_active_tokens() <= 24`, `graph_bucket_rows.is_some()`).
    let kv_cache = KvCacheManager::from_configs(&model, &cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched_cfg = SchedulerConfig::from_engine_config(&cfg, 5);
    assert_eq!(sched_cfg.max_verify_rows, 24);
    sched_cfg.max_verify_rows = 24;
    let mut sched = Scheduler::new(sched_cfg, kv_cache, metrics);
    let mut rxs = Vec::new();
    for i in 0..8 {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        rxs.push(rx);
        let sid = sched
            .enqueue(
                GenerateRequest {
                    request_id: format!("edge-{i}"),
                    prompt_tokens: vec![10 + i as u32, 20, 30],
                    max_tokens: 16,
                    ..GenerateRequest::default()
                },
                tx,
            )
            .unwrap();
        let _ = sid;
    }
    // Prefill all 8 short prompts.
    for _ in 0..8 {
        let plan = sched.prepare_next_step().unwrap();
        assert_eq!(plan.kind, StepKind::PrefillChunk);
        let sid = plan.entries[0].seq_id;
        if let Some(s) = sched.running_seq_mut(sid) {
            s.prefill_cursor = s.prompt_len();
            // Pretend every stream had 5 full pending drafts (48 rows if unclamped!).
            s.pending_drafts = vec![1, 2, 3, 4, 5];
            s.pending_verify_cap = 5;
            // Differentiate high-accept (0..4) vs low-accept (4..8).
            if sid <= 4 {
                s.record_acceptance(5, 5);
                s.record_acceptance(5, 5);
            } else {
                s.record_acceptance(0, 5);
                s.record_acceptance(0, 5);
            }
        }
    }
    let verify_plan = sched.prepare_next_step().unwrap();
    assert_eq!(verify_plan.kind, StepKind::DecodeVerify);
    assert_eq!(verify_plan.entries.len(), 8);
    assert!(
        verify_plan.total_active_tokens() <= 24,
        "defensive clamp must keep B=8 verify <= 24 rows, got {}",
        verify_plan.total_active_tokens()
    );
    assert_eq!(verify_plan.graph_bucket_rows, Some(24));
    // High-accept streams (seq 1..=4) should retain more verify drafts than low-accept streams (5..=8).
    let high_sum: usize = verify_plan.entries[0..4].iter().map(|e| e.verify_cap).sum();
    let low_sum: usize = verify_plan.entries[4..8].iter().map(|e| e.verify_cap).sum();
    assert!(high_sum > low_sum, "expected high_sum ({high_sum}) > low_sum ({low_sum})");
}

#[test]
fn fp8_markov_head_unconditional_drafter_dispatch() {
    let model = sample_v4_flash_model_config(40);
    let mut engine_cfg = EngineConfig::default();
    engine_cfg.tp_size = 2;
    engine_cfg.max_num_seqs = 8;

    let weights = ModelWeights::synthetic_for_config(&model, engine_cfg.tp_size).unwrap();
    let dw = weights.drafter.as_ref().unwrap();
    assert!(!dw.markov_head_fp8.is_null());
    assert!(!dw.markov_head_scales.is_null());

    // End-to-end DraftStep capture: `comm.markov_walk_greedy` unconditionally receives Stage-B
    // FP8 E4M3FN weights + per-row FP32 scales.
    let arena = ScratchArena::plan_with_verify_cap(
        &model,
        &engine_cfg,
        24,
        5,
        Some(24),
        DevicePtr(0x10_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(engine_cfg.tp_size, engine_cfg.tp_rank).with_markov_walk(true));
    let ops = Arc::new(MockCudaGraphOps::default());
    let mut runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let cg = ConfGateConfig::default_v4_flash(true, 5).unwrap();

    let drafter_fp8 = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        cg.clone(),
        Arc::new(weights.clone()),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &runner,
    )
    .unwrap()
    .with_defer_sequential_markov(true);
    let rep = drafter_fp8
        .run_draft_step_configured(&mut runner, 1, 5, 5, false, true, 24, true)
        .unwrap();
    assert!(rep.used_persistent_markov);
    assert_eq!(comm.markov_walk_calls.load(Ordering::Relaxed), 1);
    let args = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert_eq!(args.markov_head_weights, dw.markov_head_fp8);
    assert_eq!(args.markov_head_scales, dw.markov_head_scales);

    // Defensive null-pointer guard: if FP8 weights or scales are NULL, persistent Markov is not
    // invoked with invalid pointers.
    let mut weights_missing_fp8 = weights;
    weights_missing_fp8.drafter.as_mut().unwrap().markov_head_fp8 = DevicePtr::NULL;
    weights_missing_fp8.drafter.as_mut().unwrap().markov_head_scales = DevicePtr::NULL;
    let ops2 = Arc::new(MockCudaGraphOps::default());
    let mut runner2 = CudaGraphRunner::new(Arc::clone(&ops2) as _, &engine_cfg, true);
    let drafter_missing = DsparkDrafter::new(
        model,
        engine_cfg,
        cg,
        Arc::new(weights_missing_fp8),
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &runner2,
    )
    .unwrap()
    .with_defer_sequential_markov(true);
    let rep2 = drafter_missing
        .run_draft_step_configured(&mut runner2, 1, 5, 5, false, true, 24, true)
        .unwrap();
    assert!(!rep2.used_persistent_markov);
    assert_eq!(comm.markov_walk_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn v20_p0a_persistent_markov_skips_dead_bf16_step0_gemv_and_preserves_nongreedy() {
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 8,
        max_model_len: 1024,
        kv_cache_budget_bytes: 64 * 1024 * 1024,
        ..mock_engine_config(2, 0)
    };
    let mut weights = ModelWeights::synthetic_for_config(&model, engine_cfg.tp_size).unwrap();
    // Persistent FP8 Markov must NOT require `markov_head_bf16` to be non-null!
    let dw = weights.drafter.as_mut().unwrap();
    let saved_bf16_ptr = dw.markov_head_bf16;
    let fp8_ptr = dw.markov_head_fp8;
    let scales_ptr = dw.markov_head_scales;
    dw.markov_head_bf16 = DevicePtr::NULL;

    let arena = ScratchArena::plan_with_verify_cap(
        &model,
        &engine_cfg,
        64,
        5,
        Some(24),
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let attn = Arc::new(MockAttentionKernels::default());
    let comm = Arc::new(MockComm::new(engine_cfg.tp_size, engine_cfg.tp_rank).with_markov_walk(true));
    let ops = Arc::new(MockCudaGraphOps::default());
    let mut runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let cg = ConfGateConfig::default_v4_flash(true, 5).unwrap();

    // 1. Greedy persistent FP8 Markov (B=1 uniform and B=8 ragged):
    //    - ZERO `bf16_row_gemv` calls on side_stream or main_stream (no 33.1 MB BF16 contention),
    //    - `step0_bias_bf16 == DevicePtr::NULL`, `anchor_tokens_dev == arena.draft.anchor_tokens`,
    //    - works even when `markov_head_bf16 == DevicePtr::NULL`.
    let drafter_greedy = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        cg.clone(),
        Arc::new(weights.clone()),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &runner,
    )
    .unwrap()
    .with_defer_sequential_markov(true);

    let rep_b1 = drafter_greedy
        .run_draft_step_configured(&mut runner, 1, 5, 5, false, true, 24, true)
        .unwrap();
    assert!(rep_b1.used_persistent_markov);
    assert!(!rep_b1.markov_step0_overlapped);
    let args_b1 = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert!(args_b1.step0_bias_bf16.is_null());
    assert_eq!(args_b1.anchor_tokens_dev, arena.draft.anchor_tokens);
    assert_eq!(args_b1.markov_head_weights, fp8_ptr);
    assert_eq!(args_b1.markov_head_scales, scales_ptr);

    let rep_b8 = drafter_greedy
        .run_draft_step_configured(&mut runner, 8, 16, 3, true, true, 24, true)
        .unwrap();
    assert!(rep_b8.used_persistent_markov);
    assert!(!rep_b8.markov_step0_overlapped);
    let args_b8 = comm.last_markov_walk_args.lock().unwrap().unwrap();
    assert!(args_b8.step0_bias_bf16.is_null());
    assert_eq!(args_b8.anchor_tokens_dev, arena.draft.anchor_tokens);
    {
        let calls = exl3.calls.lock().unwrap();
        assert!(
            !calls.iter().any(|c| c.starts_with("bf16_row_gemv(")),
            "greedy persistent Markov must NOT launch dead side-stream BF16 step0 GEMV: {:?}",
            *calls
        );
    }

    // 2. Non-greedy fallback (`all_greedy = false`, e.g. temperature > 0.0):
    //    restores side-stream overlapped BF16 step-0 GEMV cleanly so stochastic sampling works.
    weights.drafter.as_mut().unwrap().markov_head_bf16 = saved_bf16_ptr;
    exl3.calls.lock().unwrap().clear();
    let ops2 = Arc::new(MockCudaGraphOps::default());
    let mut runner2 = CudaGraphRunner::new(Arc::clone(&ops2) as _, &engine_cfg, true);
    let drafter_stoch = DsparkDrafter::new(
        model,
        engine_cfg,
        cg,
        Arc::new(weights),
        arena,
        Arc::clone(&exl3) as _,
        Arc::clone(&attn) as _,
        Arc::clone(&comm) as _,
        &runner2,
    )
    .unwrap()
    .with_defer_sequential_markov(true);
    let rep_ng = drafter_stoch
        .run_draft_step_configured(&mut runner2, 1, 5, 5, false, false, 24, true)
        .unwrap();
    assert!(!rep_ng.used_persistent_markov);
    assert!(rep_ng.markov_step0_overlapped);
    {
        let calls = exl3.calls.lock().unwrap();
        assert!(
            calls.iter().any(|c| c.starts_with("bf16_row_gemv(stream=2,")),
            "non-greedy fallback must still run overlapped side-stream BF16 step0 GEMV"
        );
    }
}

#[test]
fn v21_forespark_beta_geometric_confgate_bucket_cliff_and_nspec_ext() {
    use dsv4_model::{
        resolve_boot_num_spec_tokens, select_verify_graph_bucket, DEFAULT_DSV4_GRAPH_BUCKETS,
        DEFAULT_DSV4_MULTI_ROW_SCALE,
    };

    // 1. Calibrated v22 `DEFAULT_DSV4_MULTI_ROW_SCALE` & discrete CUDA-graph bucket cliffs (incl. odd buckets 3,5,7).
    assert!((DEFAULT_DSV4_MULTI_ROW_SCALE - 0.9276).abs() < 1e-6);
    assert_eq!(DEFAULT_DSV4_GRAPH_BUCKETS, &[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]);
    assert_eq!(select_verify_graph_bucket(3, DEFAULT_DSV4_GRAPH_BUCKETS), 3);
    assert_eq!(select_verify_graph_bucket(5, DEFAULT_DSV4_GRAPH_BUCKETS), 5);
    assert_eq!(select_verify_graph_bucket(7, DEFAULT_DSV4_GRAPH_BUCKETS), 7);
    assert_eq!(select_verify_graph_bucket(8, DEFAULT_DSV4_GRAPH_BUCKETS), 8);
    assert_eq!(select_verify_graph_bucket(9, DEFAULT_DSV4_GRAPH_BUCKETS), 12);
    assert_eq!(select_verify_graph_bucket(16, DEFAULT_DSV4_GRAPH_BUCKETS), 16);
    assert_eq!(select_verify_graph_bucket(17, DEFAULT_DSV4_GRAPH_BUCKETS), 24);

    let gate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    // Anchored to live `DEFAULT_V4_FLASH_TP2_COST_MS` + `multi_row_scale=0.9276`:
    let c4_r9 = gate.multi_req_verify_cycle_cost_ms(4, 5, DEFAULT_DSV4_GRAPH_BUCKETS);
    let c8_r15 = gate.multi_req_verify_cycle_cost_ms(8, 7, DEFAULT_DSV4_GRAPH_BUCKETS);
    assert!(
        (c4_r9 - 44.3).abs() < 2.0,
        "c=4 r=9 predicted cost {c4_r9:.2} ms out of calibrated V4 Flash band"
    );
    assert!(
        c8_r15 > c4_r9 + 10.0,
        "c=8 r=15 predicted cost {c8_r15:.2} ms must exceed c=4 r=9 ({c4_r9:.2} ms)"
    );
    // Crossing bucket 8 -> 12 (`RX=8->16`) or 16 -> 24 (`RX=16->24`) produces a sharp step jump
    // strictly larger than an intra-bucket single-row step (`14 -> 15`).
    let step_intra = gate.multi_req_verify_cycle_cost_ms(4, 11, DEFAULT_DSV4_GRAPH_BUCKETS)
        - gate.multi_req_verify_cycle_cost_ms(4, 10, DEFAULT_DSV4_GRAPH_BUCKETS);
    let step_cliff8 = gate.multi_req_verify_cycle_cost_ms(4, 5, DEFAULT_DSV4_GRAPH_BUCKETS)
        - gate.multi_req_verify_cycle_cost_ms(4, 4, DEFAULT_DSV4_GRAPH_BUCKETS);
    let step_cliff16 = gate.multi_req_verify_cycle_cost_ms(4, 13, DEFAULT_DSV4_GRAPH_BUCKETS)
        - gate.multi_req_verify_cycle_cost_ms(4, 12, DEFAULT_DSV4_GRAPH_BUCKETS);
    assert!(
        step_cliff8 > step_intra + 3.0,
        "8->12 cliff {step_cliff8:.2} ms must exceed intra-bucket step {step_intra:.2} ms"
    );
    assert!(
        step_cliff16 > step_intra + 3.0,
        "16->24 cliff {step_cliff16:.2} ms must exceed intra-bucket step {step_intra:.2} ms"
    );

    // 2. Unbiased Beta-Geometric `SequenceState::record_acceptance` under right-censoring:
    //    On a deterministic geometric stream with true continuation `p = 0.85` (or `0.90`),
    //    mean posterior estimate under narrow right-censoring `v = 1` matches `v = 5` closely
    //    (eliminating the old `-0.22` downward bias at `v = 1` where `1/1` mapped to `obs = 0.75`).
    let model = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig::default();
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched = Scheduler::new(SchedulerConfig::from_engine_config(&engine_cfg, 5), kv, metrics);
    let mut rxs = Vec::new();
    let mut sids = Vec::new();
    for tag in ["v1-p90", "v5-p90", "v1-p50", "v5-p50", "v1-all-accept"] {
        let (tx, rx) = mpsc::unbounded_channel();
        rxs.push(rx);
        let sid = sched
            .enqueue(
                GenerateRequest {
                    request_id: tag.to_owned(),
                    prompt_tokens: vec![1, 2, 3],
                    max_tokens: 16,
                    ..GenerateRequest::default()
                },
                tx,
            )
            .unwrap();
        let _ = sched.prepare_next_step().unwrap();
        sched.running_seq_mut(sid).unwrap().prefill_cursor = 3;
        sids.push(sid);
    }

    // Exact expected-value trajectory comparison (`v = 1` vs `v = 5`) on deterministic PRNG draws
    // from exact geometric(p) truncated to `v`.
    let mut sim_geom = |sid: u64, p: f64, v: usize| -> f32 {
        let seq = sched.running_seq_mut(sid).unwrap();
        let mut rng: u64 = 0x517cc1b727220a95 ^ (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sum = 0.0f64;
        let burn = 40usize;
        let steps = 400usize;
        for step in 0..(burn + steps) {
            let mut acc = 0usize;
            while acc < v {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
                if u < p {
                    acc += 1;
                } else {
                    break;
                }
            }
            seq.record_acceptance(acc, v);
            if step >= burn {
                sum += seq.ema_accept_rate as f64;
            }
        }
        (sum / steps as f64) as f32
    };
    let est_v1_p90 = sim_geom(sids[0], 0.90, 1);
    let est_v5_p90 = sim_geom(sids[1], 0.90, 5);
    let est_v1_p50 = sim_geom(sids[2], 0.50, 1);
    let est_v5_p50 = sim_geom(sids[3], 0.50, 5);
    assert!(
        est_v1_p90 > 0.84 && (est_v1_p90 - est_v5_p90).abs() < 0.04,
        "right-censored v=1 p=0.90 ({est_v1_p90:.3}) must track v=5 ({est_v5_p90:.3}) without -0.22 bias"
    );
    assert!(
        (est_v1_p50 - 0.50).abs() < 0.05 && (est_v1_p50 - est_v5_p50).abs() < 0.05,
        "right-censored v=1 p=0.50 ({est_v1_p50:.3}) must track v=5 ({est_v5_p50:.3})"
    );
    // Repeated 1/1 right-censored hits MUST converge to the 0.95 ceiling (old code stalled at 0.75!).
    let seq_hit = sched.running_seq_mut(sids[4]).unwrap();
    for _ in 0..30 {
        seq_hit.record_acceptance(1, 1);
    }
    assert!(
        seq_hit.ema_accept_rate >= 0.93,
        "30x 1/1 right-censored hits must rise >= 0.93 (got {:.3})",
        seq_hit.ema_accept_rate
    );

    // 3. `ForeSpark` bucket-cliff-aware pre-draft width allocator across B=1, B=4, B=8 cohorts.
    assert_eq!(
        gate.allocate_forespark_draft_widths(&[0.25], 5, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5],
        "B=1 must remain unchanged at full k=5"
    );
    assert_eq!(
        gate.allocate_forespark_draft_widths(&[0.85, 0.85, 0.85, 0.85], 5, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5, 5, 5, 5],
        "B=4 homogeneous high-acceptance code must keep full [5,5,5,5]"
    );
    let fs_1c3p = gate.allocate_forespark_draft_widths(
        &[0.88, 0.25, 0.25, 0.25],
        5,
        24,
        DEFAULT_DSV4_GRAPH_BUCKETS,
    );
    assert_eq!(fs_1c3p, vec![5, 1, 1, 1]);
    assert_eq!(4 + fs_1c3p.iter().sum::<usize>(), 12); // drops 24 -> 12-row graph!

    let fs_2c2p = gate.allocate_forespark_draft_widths(
        &[0.85, 0.85, 0.28, 0.28],
        5,
        24,
        DEFAULT_DSV4_GRAPH_BUCKETS,
    );
    assert_eq!(fs_2c2p, vec![5, 5, 1, 1]);
    assert_eq!(4 + fs_2c2p.iter().sum::<usize>(), 16); // drops 24 -> 16-row graph!

    let fs_4prose = gate.allocate_forespark_draft_widths(
        &[0.28, 0.28, 0.28, 0.28],
        5,
        24,
        DEFAULT_DSV4_GRAPH_BUCKETS,
    );
    assert_eq!(fs_4prose, vec![1, 1, 1, 1]);
    assert_eq!(4 + fs_4prose.iter().sum::<usize>(), 8); // drops 24 -> 8-row graph!

    let fs_b8_mixed = gate.allocate_forespark_draft_widths(
        &[0.82, 0.82, 0.82, 0.82, 0.28, 0.28, 0.28, 0.28],
        5,
        24,
        DEFAULT_DSV4_GRAPH_BUCKETS,
    );
    assert_eq!(fs_b8_mixed, vec![3, 3, 3, 3, 1, 1, 1, 1]);
    let fs_b8_prose = gate.allocate_forespark_draft_widths(
        &[0.25; 8],
        5,
        24,
        DEFAULT_DSV4_GRAPH_BUCKETS,
    );
    assert_eq!(fs_b8_prose, vec![1; 8]);
    assert_eq!(8 + fs_b8_prose.iter().sum::<usize>(), 16); // drops B=8 all-prose 24 -> 16!

    // Non-`On` modes (`Off`, `Fixed`) fall back cleanly to `allocate_edgeagent_draft_widths`.
    let gate_off = ConfGateConfig::default_v4_flash(false, 5).unwrap();
    assert_eq!(
        gate_off.allocate_forespark_draft_widths(&[0.25; 4], 5, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5, 5, 5, 5]
    );

    // 4. `resolve_boot_num_spec_tokens`: defaults to `K=7` (`RX=8`-exact adaptive ConfGate window),
    //    permits legacy `--spec-tokens 8` (`<= MAX_SPEC_VERIFY_MARGIN=8`), and rejects `>= 9`.
    assert_eq!(resolve_boot_num_spec_tokens(false, 3, 5, Some(8)), 0);
    assert_eq!(resolve_boot_num_spec_tokens(true, 0, 5, Some(8)), 0);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, None), 7);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, Some(3)), 7);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, Some(6)), 7);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, Some(7)), 7);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, Some(8)), 8);
    assert_eq!(resolve_boot_num_spec_tokens(true, 3, 5, Some(9)), 7);
    let mut cg8 = ConfGateConfig::default_v4_flash(true, 8).unwrap();
    cg8.mode = ConfGateMode::Fixed(8);
    cg8.validate().unwrap();
    let mut cg_bad = ConfGateConfig::default_v4_flash(true, resolve_boot_num_spec_tokens(true, 3, 5, Some(9))).unwrap();
    cg_bad.mode = ConfGateMode::Fixed(9);
    assert!(cg_bad.validate().is_err());
}

#[test]
fn v22_confgate_k7_draft_decoupling_ema_width_and_shadow_log() {
    use dsv4_model::{
        resolve_boot_num_spec_tokens_with_draft, LiveEngineOptions, CONFGATE_LOG_ENV_VAR,
        DEFAULT_ADAPTIVE_DRAFT_TOKENS, DEFAULT_V4_FLASH_COEF, DEFAULT_DSV4_GRAPH_BUCKETS,
        DEFAULT_DSV4_MULTI_ROW_SCALE, DEFAULT_V4_FLASH_TP2_COST_MS, MAX_ADAPTIVE_DRAFT_TOKENS,
    };

    assert_eq!(DEFAULT_ADAPTIVE_DRAFT_TOKENS, 7);
    assert_eq!(MAX_ADAPTIVE_DRAFT_TOKENS, 7);
    assert_eq!(CONFGATE_LOG_ENV_VAR, "DSV4_CONF_LOG");

    // 1. Decoupled `draft_tokens` (1..=7, default 7) vs `confgate_fixed_cap` (`--spec-tokens` / `--verify-cap`).
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(false, 3, 5, Some(7), None), 0);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 0, 5, Some(7), None), 0);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, None, None), 7);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(4), None), 4);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(5), None), 5);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(6), None), 6);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(7), None), 7);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(7), Some(0)), 7);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, Some(7), Some(6)), 7);
    // Backward-compatible legacy `--spec-tokens 8` when `draft_tokens == None`.
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, None, Some(6)), 7);
    assert_eq!(resolve_boot_num_spec_tokens_with_draft(true, 3, 5, None, Some(8)), 8);

    // `LiveEngineOptions::validate()` enforces `draft_tokens in 1..=7` and `fixed_cap <= draft_tokens`.
    let mut opts = LiveEngineOptions::new(EngineConfig {
        model_dir: PathBuf::from("/tmp/dummy-dsv4"),
        ..EngineConfig::default()
    });
    opts.draft_tokens = Some(7);
    opts.validate().unwrap();
    opts.confgate_fixed_cap = Some(6);
    opts.validate().unwrap();
    opts.draft_tokens = Some(0);
    opts.confgate_fixed_cap = None;
    let err0 = opts.validate().unwrap_err().to_string();
    assert!(err0.contains("draft_tokens"), "unexpected err: {err0}");
    opts.draft_tokens = Some(11);
    let err11 = opts.validate().unwrap_err().to_string();
    assert!(err11.contains("draft_tokens"), "unexpected err: {err11}");
    opts.draft_tokens = Some(6);
    opts.confgate_fixed_cap = Some(7);
    let err_cap = opts.validate().unwrap_err().to_string();
    assert!(err_cap.contains("confgate_fixed_cap"), "unexpected err: {err_cap}");

    // 2. Live-calibrated `K=7` defaults (`DEFAULT_V4_FLASH_TP2_COST_MS`, `DEFAULT_V4_FLASH_COEF`, `0.9276`).
    let gate7 = ConfGateConfig::default_v4_flash(true, 7).unwrap();
    assert_eq!(gate7.mode, ConfGateMode::On);
    assert_eq!(gate7.coef, DEFAULT_V4_FLASH_COEF);
    assert_eq!(gate7.cost, DEFAULT_V4_FLASH_TP2_COST_MS);
    assert!((gate7.multi_row_scale - DEFAULT_DSV4_MULTI_ROW_SCALE).abs() < 1e-6);
    assert_eq!(gate7.coef.len(), 7);
    assert_eq!(gate7.cost.len(), 8);
    assert!((gate7.coef[5].0 - 0.63542).abs() < 1e-5 && (gate7.coef[5].1 - (-0.53950)).abs() < 1e-5);
    assert!((gate7.coef[6].0 - 0.74257).abs() < 1e-5 && (gate7.coef[6].1 - (-1.04675)).abs() < 1e-5);
    // High confidence unlocks cap=7; low confidence truncates sharply below 7.
    assert_eq!(gate7.compute_cap(&[-0.005; 7]), 7);
    assert!(gate7.compute_cap(&[-2.5; 7]) <= 1);

    // 3. `B=1` EMA dynamic pre-draft width (`drafter.rs`):
    //    - Active ONLY when `b == 1 && mode == ConfGateMode::On && max_spec > 5`.
    //    - No `0.58..0.70 -> 6` dead zone: `p_hat < 0.55 -> 5`, `>= 0.55 -> max_spec` (so cold-start
    //      `0.65` and code/rag/math/extraction immediately draft `7` while prose `< 0.55` stays at `5`).
    //    - Disabled for `max_spec <= 5`, `ConfGateMode::Fixed(k)` (shadow capture!), and `Off`.
    let gate5 = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    assert_eq!(
        gate5.allocate_forespark_draft_widths(&[0.25], 5, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[0.40], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[0.549], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[0.649], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[0.65], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![7]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[0.88], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![7]
    );
    assert_eq!(
        gate7.allocate_forespark_draft_widths(&[f32::NAN], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    // Clamped to `max_spec = 6` when booted with `--draft-tokens 6`.
    let gate6 = ConfGateConfig::default_v4_flash(true, 6).unwrap();
    assert_eq!(
        gate6.allocate_forespark_draft_widths(&[0.45], 6, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![5]
    );
    assert_eq!(
        gate6.allocate_forespark_draft_widths(&[0.65], 6, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![6]
    );
    assert_eq!(
        gate6.allocate_forespark_draft_widths(&[0.85], 6, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![6]
    );
    // Shadow capture (`ConfGateMode::Fixed(7)`) & `Off` ALWAYS draft full `7` even for low `p_hat`.
    let mut gate7_fixed = gate7.clone();
    gate7_fixed.mode = ConfGateMode::Fixed(7);
    assert_eq!(
        gate7_fixed.allocate_forespark_draft_widths(&[0.25], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![7]
    );
    let gate7_off = ConfGateConfig::default_v4_flash(false, 7).unwrap();
    assert_eq!(
        gate7_off.allocate_forespark_draft_widths(&[0.25], 7, 24, DEFAULT_DSV4_GRAPH_BUCKETS),
        vec![7]
    );

    // 4. End-to-end zero-GPU-sync `DSV4_CONF_LOG` JSONL shadow logger (`B=1` logged, `B=2` skipped).
    let tmp_log = std::env::temp_dir().join(format!(
        "dsv4_conf_log_test_{}_{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_file(&tmp_log);

    let model = sample_v4_flash_model_config(2);
    let engine_cfg = EngineConfig {
        max_model_len: 4096,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 64 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        64,
        7,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3: Arc<dyn Exl3Kernels> = Arc::new(MockExl3Kernels::default());
    let attn: Arc<dyn AttentionKernels> = Arc::new(MockAttentionKernels::default());
    let comm: Arc<dyn CommBackend> = Arc::new(MockComm::new(1, 0));
    let runner = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, false);
    let drafter = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        gate7_fixed,
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3),
        Arc::clone(&attn),
        Arc::clone(&comm),
        &runner,
    )
    .unwrap();
    let pipe = Dsv4Pipeline::new(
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
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 7),
        kv,
        Arc::clone(&metrics),
    );
    let tok: Arc<dyn ChatTokenizer> = Arc::new(MockTokenizer::new());
    let mut logits_model = MockLogitsModel::new(model.vocab_size, vec![6; 32]);
    logits_model.draft_mismatch_step = Some(5); // accept 5 out of 7 drafts (positions 0..4 match, pos 5 rejects)
    let logits: Arc<dyn LogitsBackend> = Arc::new(logits_model);

    let mut engine = Dsv4Engine::new(
        pipe,
        Some(drafter),
        sched,
        Arc::new(LocalTpChannel),
        tok,
        logits,
        metrics,
    )
    .with_conf_log_path(&tmp_log)
    .unwrap();

    // Run a single B=1 request for 20 tokens (multiple speculative verify steps at K=7).
    let (tx1, _rx1) = mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "shadow-b1".to_owned(),
                prompt_tokens: vec![2, 3, 4],
                max_tokens: 20,
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx1,
        )
        .unwrap();
    while engine.step_once().unwrap().is_some() {}

    let content_b1 = std::fs::read_to_string(&tmp_log).unwrap();
    let b1_lines: Vec<serde_json::Value> = content_b1
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid confgate_fit JSONL"))
        .collect();
    assert!(
        b1_lines.len() >= 2,
        "expected >= 2 B=1 shadow records, got {}",
        b1_lines.len()
    );
    for rec in &b1_lines {
        let logq = rec["logq"].as_array().expect("logq array");
        assert_eq!(logq.len(), 7);
        assert!(logq.iter().all(|v| v.as_f64().is_some_and(|x| x.is_finite() && x <= 0.0)));
        assert_eq!(rec["cap"].as_u64(), Some(7));
        assert_eq!(rec["accepted"].as_u64(), Some(5));
        assert_eq!(rec["drafts"].as_u64(), Some(7));
        assert!(rec["t"].as_f64().is_some_and(|t| t > 1_000_000_000.0));
    }

    // Now run two concurrent requests (B=2) and confirm ZERO additional lines are written during B=2 steps!
    let (tx2a, _rx2a) = mpsc::unbounded_channel();
    let (tx2b, _rx2b) = mpsc::unbounded_channel();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "shadow-b2-a".to_owned(),
                prompt_tokens: vec![2, 3, 4],
                max_tokens: 24,
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx2a,
        )
        .unwrap();
    engine
        .enqueue(
            GenerateRequest {
                request_id: "shadow-b2-b".to_owned(),
                prompt_tokens: vec![2, 3, 4],
                max_tokens: 24,
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx2b,
        )
        .unwrap();
    // Prefill both requests, then verify that a simultaneous B=2 DecodeVerify step appends 0 lines.
    let mut saw_b2_decode = false;
    loop {
        let count_before = std::fs::read_to_string(&tmp_log).unwrap().lines().count();
        let Some(step) = engine.step_once().unwrap() else {
            break;
        };
        if step.plan.kind == StepKind::DecodeVerify && step.plan.entries.len() == 2 {
            let count_after = std::fs::read_to_string(&tmp_log).unwrap().lines().count();
            assert_eq!(
                count_after, count_before,
                "B=2 DecodeVerify step must NOT append to DSV4_CONF_LOG"
            );
            saw_b2_decode = true;
            break;
        }
    }
    assert!(saw_b2_decode, "expected simultaneous B=2 DecodeVerify step");

    let _ = std::fs::remove_file(&tmp_log);
}
