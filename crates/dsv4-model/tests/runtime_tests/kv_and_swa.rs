// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn kv_cache_262k_geometry_and_circular_buffer_spec() {
    let model = sample_v4_flash_model_config(40);
    let engine = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 12 * 1024 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };

    let geom = KvPoolGeometry::from_configs(&model, &engine).unwrap();
    assert_eq!(geom.block_size, 64);
    assert_eq!(geom.source_layers.len(), 38); // L2..L39
    assert_eq!(geom.circular_specs.len(), 38); // cr=4 / cr=128
    for spec in &geom.circular_specs {
        assert!(spec.compress_ratio == 4 || spec.compress_ratio == 128);
        assert!(
            spec.capacity_states >= MIN_CIRCULAR_BUFFER_STATES,
            "CircularBufferSpec must hold >= MIN_CIRCULAR_BUFFER_STATES"
        );
    }
    assert!(geom.num_blocks > 0);
    assert!(geom.verify_device_headroom(20 * 1024 * 1024 * 1024, 256 * 1024 * 1024).is_ok());
    assert!(geom.verify_device_headroom(1024 * 1024, 0).is_err());
}

#[test]
fn paged_prefix_cache_hits_salt_isolation_and_deterministic_eviction() {
    let model = sample_v4_flash_model_config(4);
    let engine = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        // Small explicit budget to force deterministic LRU eviction in test.
        kv_cache_budget_bytes: 16 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let mut geom = KvPoolGeometry::from_configs(&model, &engine).unwrap();
    geom.num_blocks = 7; // Exact 7 physical blocks for tight eviction assertions (3+1+3=7).
    let mut kv = KvCacheManager::new(geom);
    let metrics = MetricsRegistry::new();

    // Sequence 1: 150 tokens -> 3 blocks allocated (2 full blocks sealed on commit).
    let prompt_a: Vec<u32> = (10..160).collect();
    let st1 = kv
        .allocate_sequence(1, &prompt_a, Some("salt-A"), false, &metrics)
        .unwrap();
    assert_eq!(st1.cached_tokens, 0);
    assert_eq!(st1.block_table.len(), 3);
    kv.commit_computed_tokens(1, &prompt_a).unwrap();
    assert_eq!(metrics.prefix_cache_queries_total.load(Ordering::Relaxed), 150);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 0);

    // Sequence 2: same prefix + same salt -> hits 2 full blocks (128 tokens)!
    let mut prompt_a2 = prompt_a[..135].to_vec();
    prompt_a2.extend([999, 1000, 1001]);
    let st2 = kv
        .allocate_sequence(2, &prompt_a2, Some("salt-A"), false, &metrics)
        .unwrap();
    assert_eq!(st2.cached_tokens, 128);
    assert_eq!(metrics.prefix_cache_queries_total.load(Ordering::Relaxed), 150 + 138);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 128);

    // Sequence 3: identical tokens, DIFFERENT `cache_salt` -> 0 hits!
    let st3 = kv
        .allocate_sequence(3, &prompt_a[..130], Some("salt-B"), false, &metrics)
        .unwrap();
    assert_eq!(st3.cached_tokens, 0);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 128);

    // Release seq 1 and seq 2 -> seq 1's 2 hashed blocks remain cached, seq 3 uses 3 blocks.
    assert!(kv.release_sequence(1));
    assert!(kv.release_sequence(2));
    assert!(kv.release_sequence(3));
    assert_eq!(kv.stats().active_pinned_blocks, 0);
    assert_eq!(kv.stats().evictable_cached_blocks, 2);

    // Request with `skip_prefix_read = true` (prompt_logprobs) gets 0 hits and doesn't touch counters.
    let q_before = metrics.prefix_cache_queries_total.load(Ordering::Relaxed);
    let h_before = metrics.prefix_cache_hits_total.load(Ordering::Relaxed);
    let st4 = kv
        .allocate_sequence(4, &prompt_a, Some("salt-A"), true, &metrics)
        .unwrap();
    assert_eq!(st4.cached_tokens, 0);
    assert_eq!(metrics.prefix_cache_queries_total.load(Ordering::Relaxed), q_before);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), h_before);
    assert!(kv.release_sequence(4));

    // Allocate 7 fresh blocks under a brand-new salt -> forces deterministic eviction of the 2 cached blocks.
    let long_fresh: Vec<u32> = (500..940).collect(); // 440 tokens = 7 blocks
    let st5 = kv
        .allocate_sequence(5, &long_fresh, Some("salt-evict"), false, &metrics)
        .unwrap();
    assert_eq!(st5.block_table.len(), 7);
    assert_eq!(kv.stats().total_evictions, 2);
    assert_eq!(kv.stats().active_pinned_blocks, 7);

    // Next allocation while all 7 blocks are pinned must fail cleanly with Capacity (zero swap/panic).
    assert!(kv
        .allocate_sequence(6, &[1, 2, 3], Some("salt-full"), false, &metrics)
        .is_err());

    // Truncate rollback rewinds block count & circular buffer state cleanly.
    let cow = kv.truncate_sequence(5, 70).unwrap();
    assert!(cow.is_none()); // unhashed tail block needs no CoW copy
    assert_eq!(kv.seq_state(5).unwrap().block_table.len(), 2);
    assert_eq!(kv.seq_state(5).unwrap().num_tokens, 70);
    assert!(kv.release_sequence(5));
}

#[test]
fn kv_cache_cow_truncate_inside_hashed_block_preserves_prefix_index() {
    let model = sample_v4_flash_model_config(4);
    let engine = EngineConfig {
        kv_cache_budget_bytes: 32 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let mut kv = KvCacheManager::from_configs(&model, &engine).unwrap();
    let metrics = MetricsRegistry::new();

    // Seq 1 commits 2 full hashed blocks (128 tokens).
    let toks1: Vec<u32> = (100..228).collect();
    kv.allocate_sequence(1, &toks1, Some("cow"), false, &metrics)
        .unwrap();
    kv.commit_computed_tokens(1, &toks1).unwrap();
    let orig_b1 = kv.seq_state(1).unwrap().block_table[1];

    // Seq 2 shares block 0 & block 1 from prefix cache.
    let mut toks2 = toks1.clone();
    toks2.push(999);
    let st2 = kv
        .allocate_sequence(2, &toks2, Some("cow"), false, &metrics)
        .unwrap();
    assert_eq!(st2.cached_tokens, 128);
    assert_eq!(st2.block_table[1], orig_b1);

    // Truncate seq 1 strictly INSIDE hashed block 1 (at 100 tokens) -> CoW allocates fresh block
    // and returns a `KvCowBlockCopy` descriptor keeping `orig_b1` pinned until copy completes!
    let cow = kv
        .truncate_sequence(1, 100)
        .unwrap()
        .expect("truncating inside hashed block must return KvCowBlockCopy");
    let new_b1 = kv.seq_state(1).unwrap().block_table[1];
    assert_ne!(new_b1, orig_b1);
    assert_eq!(cow.src_block, orig_b1);
    assert_eq!(cow.dst_block, new_b1);
    assert_eq!(cow.valid_tokens, 100 % 64);
    assert_eq!(kv.seq_state(1).unwrap().hashed_blocks, 1);

    // Complete CoW copy after GPU slots `[0..36)` are copied from `orig_b1` -> `new_b1`.
    kv.complete_cow_copy(cow);

    // Seq 1 writes divergent tokens 100..128 and commits cleanly without corrupting seq 2's cached block.
    let mut toks1_div = toks1[..100].to_vec();
    toks1_div.extend(500..528);
    kv.commit_computed_tokens(1, &toks1_div).unwrap();
    assert_eq!(kv.seq_state(2).unwrap().block_table[1], orig_b1);

    kv.release_sequence(1);
    kv.release_sequence(2);
    assert_eq!(kv.stats().active_pinned_blocks, 0);

    // Single-owner CoW check: `orig_b1` stays pinned during CoW copy even with no second reader,
    // preventing eviction before GPU copy completes, then releases cleanly on `complete_cow_copy`.
    let toks3: Vec<u32> = (300..428).collect();
    kv.allocate_sequence(3, &toks3, Some("cow-single"), false, &metrics)
        .unwrap();
    kv.commit_computed_tokens(3, &toks3).unwrap();
    let single_b1 = kv.seq_state(3).unwrap().block_table[1];
    let cow_single = kv.truncate_sequence(3, 80).unwrap().unwrap();
    assert_eq!(cow_single.src_block, single_b1);
    assert_eq!(cow_single.valid_tokens, 80 % 64);
    // Block 0 + fresh block 1 + temporarily pinned `single_b1` = 3 pinned blocks!
    assert_eq!(kv.stats().active_pinned_blocks, 3);
    kv.complete_cow_copy(cow_single);
    assert_eq!(kv.stats().active_pinned_blocks, 2);
    kv.release_sequence(3);
    assert_eq!(kv.stats().active_pinned_blocks, 0);
}

#[test]
fn swa_prefix_cache_cap_blocks_unverified_partial_and_evicted_hits() {
    let mut model = sample_v4_flash_model_config(4);
    model.compress_ratios = vec![0, 0, 4, 4];
    model.index_source_layer_ids = vec![2, 3];
    let engine_cfg = EngineConfig {
        max_model_len: 262_144,
        max_num_seqs: 4,
        kv_cache_budget_bytes: 64 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let mut sched = Scheduler::new(
        SchedulerConfig::from_engine_config(&engine_cfg, 0),
        kv,
        Arc::clone(&metrics),
    );

    // Seed 3 full cached blocks (192 tokens) under salt "swa-guard".
    let prompt_seed: Vec<u32> = (1000..1210).collect(); // 210 tokens -> 3 full blocks (192)
    let (tx0, _rx0) = mpsc::unbounded_channel();
    let s0 = sched
        .enqueue(
            GenerateRequest {
                request_id: "seed".to_owned(),
                prompt_tokens: prompt_seed.clone(),
                max_tokens: 4,
                cache_salt: Some("swa-guard".to_owned()),
                ..GenerateRequest::default()
            },
            tx0,
        )
        .unwrap();
    let _ = sched.prepare_next_step().unwrap();
    sched
        .kv_cache_mut()
        .commit_computed_tokens(s0, &prompt_seed)
        .unwrap();
    let snap_b1 = sched.kv_cache().seq_state(s0).unwrap().block_table[1].0;
    sched.finish_sequence(s0, true);

    // Confirm radix probe sees all 3 cached blocks `[64, 128, 192]`.
    let matched = sched
        .kv_cache()
        .peek_prefix_matches(&prompt_seed, Some("swa-guard"));
    assert_eq!(matched.len(), 3);
    assert_eq!(matched[1], (snap_b1, 128));
    assert_eq!(matched[2].1, 192);

    // 1. Only `snap_b1` (128 tokens) has a verified SWA snapshot -> hit MUST cap to 128 (NOT 192!).
    let (tx1, _rx1) = mpsc::unbounded_channel();
    let s1 = sched
        .enqueue(
            GenerateRequest {
                request_id: "partial-snap".to_owned(),
                prompt_tokens: prompt_seed.clone(),
                max_tokens: 4,
                cache_salt: Some("swa-guard".to_owned()),
                ..GenerateRequest::default()
            },
            tx1,
        )
        .unwrap();
    let plan1 = sched
        .prepare_next_step_with_swa_cap(&|m| {
            for &(blk, toks) in m.iter().rev() {
                if blk == snap_b1 && toks == 128 {
                    return Some(toks);
                }
            }
            Some(0)
        })
        .unwrap();
    assert_eq!(plan1.entries[0].cached_tokens, 128);
    assert_eq!(plan1.entries[0].start_pos, 128);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 128);
    sched.finish_sequence(s1, true);

    // 2. Evicted / absent SWA snapshot (`Some(0)`) -> hit MUST cap to 0 (full cold recompute, zero inflated hits!).
    let (tx2, _rx2) = mpsc::unbounded_channel();
    let s2 = sched
        .enqueue(
            GenerateRequest {
                request_id: "evicted-snap".to_owned(),
                prompt_tokens: prompt_seed.clone(),
                max_tokens: 4,
                cache_salt: Some("swa-guard".to_owned()),
                ..GenerateRequest::default()
            },
            tx2,
        )
        .unwrap();
    let plan2 = sched.prepare_next_step_with_swa_cap(&|_| Some(0)).unwrap();
    assert_eq!(plan2.entries[0].cached_tokens, 0);
    assert_eq!(plan2.entries[0].start_pos, 0);
    assert_eq!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed), 128);
    sched.finish_sequence(s2, true);

    // 3. `(phys_blk, block_hash)` verification: same `phys_blk` with wrong/recycled hash MUST cap to 0,
    //    while matching `(phys_blk, exact_hash)` hits 128 and carries `cached_block_hash` on `StepSeqEntry`!
    let matched_h = sched
        .kv_cache()
        .peek_prefix_matches_with_hash(&prompt_seed, Some("swa-guard"));
    let exact_hash_b1 = matched_h[1].1;
    let stale_hash = exact_hash_b1 ^ 0xDEAD_BEEF;

    let (tx3, _rx3) = mpsc::unbounded_channel();
    let s3 = sched
        .enqueue(
            GenerateRequest {
                request_id: "stale-hash".to_owned(),
                prompt_tokens: prompt_seed.clone(),
                max_tokens: 4,
                cache_salt: Some("swa-guard".to_owned()),
                ..GenerateRequest::default()
            },
            tx3,
        )
        .unwrap();
    let plan3 = sched
        .prepare_next_step_with_swa_hash_cap(&|m| {
            for &(blk, h, toks) in m.iter().rev() {
                if blk == snap_b1 && h == stale_hash && toks == 128 {
                    return Some(toks);
                }
            }
            Some(0)
        })
        .unwrap();
    assert_eq!(plan3.entries[0].cached_tokens, 0);
    assert!(plan3.entries[0].cached_block_hash.is_none());
    sched.finish_sequence(s3, true);

    let (tx4, _rx4) = mpsc::unbounded_channel();
    let s4 = sched
        .enqueue(
            GenerateRequest {
                request_id: "exact-hash".to_owned(),
                prompt_tokens: prompt_seed,
                max_tokens: 4,
                cache_salt: Some("swa-guard".to_owned()),
                ..GenerateRequest::default()
            },
            tx4,
        )
        .unwrap();
    let plan4 = sched
        .prepare_next_step_with_swa_hash_cap(&|m| {
            for &(blk, h, toks) in m.iter().rev() {
                if blk == snap_b1 && h == exact_hash_b1 && toks == 128 {
                    return Some(toks);
                }
            }
            Some(0)
        })
        .unwrap();
    assert_eq!(plan4.entries[0].cached_tokens, 128);
    assert_eq!(plan4.entries[0].cached_block_hash, Some(exact_hash_b1));
    assert!(plan4.entries[0].repeat_block_hash.is_some());
    sched.finish_sequence(s4, true);
}

#[test]
fn nocache_salt_skips_swa_snapshot_hashes_and_fused_softmax_matches_exact() {
    let model_cfg = sample_v4_flash_model_config(4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        max_model_len: 1024,
        kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..EngineConfig::default()
    };
    let geom = KvPoolGeometry::from_configs(&model_cfg, &engine_cfg).unwrap();
    let kv = KvCacheManager::new(geom);
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 0);
    sched_cfg.prefill_chunk_size = 256;
    let mut sched = Scheduler::new(sched_cfg, kv, metrics);

    let (tx1, _rx1) = tokio::sync::mpsc::unbounded_channel();
    let mut req_nocache = GenerateRequest {
        request_id: "r-nocache".to_owned(),
        prompt_tokens: (1..=128u32).collect(),
        max_tokens: 4,
        cache_salt: Some("nocache-chatcmpl-1".to_owned()),
        ..GenerateRequest::default()
    };
    let id_nc = sched.enqueue(req_nocache.clone(), tx1).unwrap();
    let plan_nc = sched.prepare_next_step().unwrap();
    assert_eq!(plan_nc.entries[0].seq_id, id_nc);
    assert!(plan_nc.entries[0].is_prefill_final);
    assert!(plan_nc.entries[0].repeat_block_hash.is_none());
    assert!(plan_nc.entries[0].full_block_hash.is_none());
    sched.finish_sequence(id_nc, true);

    let (tx2, _rx2) = tokio::sync::mpsc::unbounded_channel();
    req_nocache.request_id = "r-cached".to_owned();
    req_nocache.cache_salt = Some("shared-salt".to_owned());
    let id_c = sched.enqueue(req_nocache, tx2).unwrap();
    let plan_c = sched.prepare_next_step().unwrap();
    assert_eq!(plan_c.entries[0].seq_id, id_c);
    assert!(plan_c.entries[0].repeat_block_hash.is_some());
    assert!(plan_c.entries[0].full_block_hash.is_some());
    sched.finish_sequence(id_c, true);

    // Fused `softmax_with_temperature_and_log_q_max` exactness at T=1.0 and T=0.7.
    let logits: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.137).sin() * 3.5).collect();
    let ref_red = fused_markov_step_reduce(&logits).unwrap();
    for &temp in &[1.0f32, 0.7f32] {
        let ref_probs = dsv4_model::drafter::softmax_with_temperature(&logits, temp).unwrap();
        let (fused_probs, fused_log_q_max) =
            dsv4_model::softmax_with_temperature_and_log_q_max(&logits, temp).unwrap();
        assert!(
            (fused_log_q_max - ref_red.log_q_max).abs() < 1e-6,
            "temp={temp} log_q_max mismatch: {fused_log_q_max} vs {}",
            ref_red.log_q_max
        );
        assert_eq!(fused_probs.len(), ref_probs.len());
        for (a, b) in fused_probs.iter().zip(ref_probs.iter()) {
            assert!((a - b).abs() < 1e-12, "temp={temp} prob mismatch: {a} vs {b}");
        }
    }

    if std::env::var("DSV4_PROFILE_TIMING").is_err() {
        assert!(!dsv4_model::profile_timing_enabled());
    }
}

#[test]
fn wave3_swa_prefix_cache_b_minus_128_and_decode_reply_retention() {
    use std::collections::HashSet;
    use std::sync::Mutex;
    use dsv4_model::{
        verify_swa_page_chain, DraftProposal, DraftSeqInput, LiveGpuBridge, StepPlan,
        SwaPageCapture, UnusedLogitsBackend,
    };

    // Part A: Pure `verify_swa_page_chain` contract (`b - 128 .. b` + hash anti-aliasing).
    let captured_set: HashSet<(u32, u64)> =
        [(11, 0x1111), (12, 0x2222), (13, 0x3333)].into_iter().collect();
    let matched_all = vec![
        (10, 0x0000, 64),
        (11, 0x1111, 128),
        (12, 0x2222, 192),
        (13, 0x3333, 256),
    ];
    assert_eq!(
        verify_swa_page_chain(&matched_all, 128, 64, |p, h| captured_set.contains(&(p, h))),
        256
    );
    // Diverging inside block 3 (`N mod 128 < 64` bug): blocks 1 & 2 are present -> hits 192 (NOT 0!).
    assert_eq!(
        verify_swa_page_chain(&matched_all[..3], 128, 64, |p, h| captured_set.contains(&(p, h))),
        192
    );
    // Block 0 not captured -> safely refuses 128/64 hit.
    assert_eq!(
        verify_swa_page_chain(&matched_all[..2], 128, 64, |p, h| captured_set.contains(&(p, h))),
        0
    );
    // Recycled physical block 12 with a stale hash -> safely returns 0 (never aliases!).
    let stale_matched = vec![(10, 0x0000, 64), (11, 0x1111, 128), (12, 0x9999, 192)];
    assert_eq!(
        verify_swa_page_chain(&stale_matched, 128, 64, |p, h| captured_set.contains(&(p, h))),
        0
    );

    // Part B: End-to-end `Dsv4Engine` with an in-memory per-page SWA cache bridge.
    struct SwaPageMockBridge {
        pages: Mutex<HashSet<(u32, u64)>>,
        captured_log: Mutex<Vec<SwaPageCapture>>,
        emit_tok: u32,
    }
    impl LiveGpuBridge for SwaPageMockBridge {
        fn execute_cow_copies(&self, _: &[(u32, u32, usize)]) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn stage_forward_inputs(&self, _: &StepPlan, _: usize) -> dsv4_core::Result<()> {
            Ok(())
        }
        fn read_target_argmax_slice(&self, _: usize, count: usize) -> dsv4_core::Result<Vec<u32>> {
            Ok(vec![self.emit_tok; count])
        }
        fn read_target_logits_slice(
            &self,
            _: usize,
            count: usize,
            _: usize,
            _: bool,
        ) -> dsv4_core::Result<Vec<Vec<f32>>> {
            let mut row = vec![-1.0f32; 128];
            row[self.emit_tok as usize] = 8.0;
            Ok(vec![row; count])
        }
        fn capture_swa_pages(&self, captures: &[SwaPageCapture]) -> dsv4_core::Result<()> {
            let mut pages = self.pages.lock().unwrap();
            let mut log = self.captured_log.lock().unwrap();
            for &cap in captures {
                pages.insert((cap.phys_block, cap.block_hash));
                log.push(cap);
            }
            Ok(())
        }
        fn verified_swa_prefix_tokens_hashed(
            &self,
            matched_blocks: &[(u32, u64, usize)],
        ) -> Option<usize> {
            let pages = self.pages.lock().unwrap();
            Some(verify_swa_page_chain(matched_blocks, 128, 64, |p, h| {
                pages.contains(&(p, h))
            }))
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

    let mut model = sample_v4_flash_model_config(40);
    model.compress_ratios.iter_mut().skip(2).for_each(|cr| *cr = 4);
    let engine_cfg = EngineConfig {
        max_num_seqs: 4,
        kv_cache_budget_bytes: 1024 * 1024 * 1024,
        ..mock_engine_config(1, 0)
    };
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let arena = ScratchArena::plan(&model, &engine_cfg, 2048, 5, DevicePtr(0x10_0000)).unwrap();
    let (pipeline, _backends) =
        build_mock_pipeline(&model, &engine_cfg, weights, arena, false).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let geom = KvPoolGeometry::from_configs(&model, &engine_cfg).unwrap();
    let kv = KvCacheManager::new(geom);
    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 0);
    sched_cfg.prefill_chunk_size = 2048;
    sched_cfg.sliding_window = model.sliding_window;
    let scheduler = Scheduler::new(sched_cfg, kv, Arc::clone(&metrics));
    let bridge = Arc::new(SwaPageMockBridge {
        pages: Mutex::new(HashSet::new()),
        captured_log: Mutex::new(Vec::new()),
        emit_tok: 40,
    });
    let mut engine = Dsv4Engine::new(
        pipeline,
        None,
        scheduler,
        Arc::new(LocalTpChannel),
        Arc::new(MockTokenizer::new()),
        Arc::new(UnusedLogitsBackend),
        Arc::clone(&metrics),
    )
    .with_live_bridge(Arc::clone(&bridge) as _);

    let make_prompt = |len: usize, seed: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 10 + (((i * 31 + (i / 64) * 17 + seed) % 100) as u32))
            .collect()
    };
    let run_req = |engine: &mut Dsv4Engine, req: GenerateRequest| -> usize {
        let (tx, mut rx) = mpsc::unbounded_channel();
        engine.enqueue(req, tx).unwrap();
        let mut steps = 0usize;
        while engine.step_once().unwrap().is_some() {
            steps += 1;
            assert!(steps < 512, "engine step loop did not terminate");
        }
        let first = rx.try_recv().unwrap().unwrap();
        first.cached_tokens
    };

    // Scenario 1: N = 266 (266 % 128 = 10 < 64) captures blocks [1, 2, 3]; follow-up diverging at
    // token 200 hits 192 tokens instead of missing completely.
    let p1 = make_prompt(266, 0);
    let cached1 = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "t1".to_owned(),
            prompt_tokens: p1.clone(),
            max_tokens: 1,
            cache_salt: Some("s-b128".to_owned()),
            ..GenerateRequest::default()
        },
    );
    assert_eq!(cached1, 0);
    {
        let log = bridge.captured_log.lock().unwrap();
        let blocks: Vec<usize> = log.iter().map(|c| c.logical_block).collect();
        assert_eq!(blocks, vec![1, 2, 3]);
    }
    let mut p2 = p1[..200].to_vec();
    p2.extend(make_prompt(40, 7));
    let cached2 = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "t2".to_owned(),
            prompt_tokens: p2,
            max_tokens: 1,
            cache_salt: Some("s-b128".to_owned()),
            ..GenerateRequest::default()
        },
    );
    assert_eq!(cached2, 192, "b-128 tail retention must hit 192 tokens when N mod 128 < 64");

    // Scenario 2: Decode-filled reply block retention across BOTH Continue (block 4 @ 320) AND
    // Finished (block 5 @ 384), enabling a multi-turn follow-up to hit all 384 tokens!
    bridge.captured_log.lock().unwrap().clear();
    let reply_prompt = make_prompt(266, 13);
    let _ = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "mt-1".to_owned(),
            prompt_tokens: reply_prompt.clone(),
            max_tokens: 119, // 266 + 118 decode steps = 384 computed tokens on EmitOutcome::Finished!
            cache_salt: Some("s-mt".to_owned()),
            ..GenerateRequest::default()
        },
    );
    {
        let log = bridge.captured_log.lock().unwrap();
        let blocks: Vec<usize> = log.iter().map(|c| c.logical_block).collect();
        assert!(blocks.contains(&4), "decode Continue must capture newly sealed block 4");
        assert!(blocks.contains(&5), "decode Finished must capture newly sealed block 5");
    }
    let mut followup = reply_prompt;
    followup.extend(std::iter::repeat(40u32).take(118)); // exact 384-token Turn 1 prompt + reply
    followup.extend(make_prompt(20, 29));
    let cached_mt = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "mt-2".to_owned(),
            prompt_tokens: followup,
            max_tokens: 1,
            cache_salt: Some("s-mt".to_owned()),
            ..GenerateRequest::default()
        },
    );
    assert_eq!(
        cached_mt, 384,
        "multi-turn follow-up must achieve prefix-cache hit over decode-filled reply blocks"
    );

    // Scenario 3: Shared-prefix junction anchor J = 2560 on a 6000-token prompt captures exact
    // SWA pages [38, 39] mid-prefill so a follow-up sharing [0..2560) hits 2560 tokens!
    bridge.captured_log.lock().unwrap().clear();
    let long_p = make_prompt(6_000, 41);
    let cached_long = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "junction-1".to_owned(),
            prompt_tokens: long_p.clone(),
            max_tokens: 1,
            cache_salt: Some("s-junction".to_owned()),
            prefix_junction_anchors: vec![2_560],
            ..GenerateRequest::default()
        },
    );
    assert_eq!(cached_long, 0);
    {
        let log = bridge.captured_log.lock().unwrap();
        let blocks: Vec<usize> = log.iter().map(|c| c.logical_block).collect();
        assert!(
            blocks.contains(&38) && blocks.contains(&39),
            "junction anchor J=2560 must capture SWA pages [38, 39], got {blocks:?}"
        );
    }
    let mut shared_followup = long_p[..2_560].to_vec();
    shared_followup.extend(make_prompt(140, 53));
    let cached_j = run_req(
        &mut engine,
        GenerateRequest {
            request_id: "junction-2".to_owned(),
            prompt_tokens: shared_followup,
            max_tokens: 1,
            cache_salt: Some("s-junction".to_owned()),
            ..GenerateRequest::default()
        },
    );
    assert_eq!(
        cached_j, 2_560,
        "follow-up sharing prefix up to junction anchor J=2560 must hit all 2560 tokens"
    );
}

#[test]
fn wave3_swa_page_cache_bounded_recycling_and_async_event_dag() {
    use dsv4_core::{SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS};
    use dsv4_model::{
        compute_swa_page_cache_capacity, parse_swa_page_cache_mb_str, SwaCopyOps, SwaPageCache,
        SwaPageCapture, DEFAULT_SWA_PAGE_CACHE_MB,
    };

    // 1. Exact byte budget calculation & env var parsing (`<= 256 MiB`/rank default, `0` disables).
    assert_eq!(parse_swa_page_cache_mb_str(None), DEFAULT_SWA_PAGE_CACHE_MB);
    assert_eq!(parse_swa_page_cache_mb_str(Some("")), DEFAULT_SWA_PAGE_CACHE_MB);
    assert_eq!(parse_swa_page_cache_mb_str(Some("128")), 128);
    assert_eq!(parse_swa_page_cache_mb_str(Some("0")), 0);
    assert_eq!(parse_swa_page_cache_mb_str(Some("not-a-num")), DEFAULT_SWA_PAGE_CACHE_MB);

    let page_stride = SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN; // 64 * 528 = 33,792 B
    let (cap_256, slab_256) = compute_swa_page_cache_capacity(256, 43, page_stride);
    assert_eq!(cap_256, 184);
    assert_eq!(slab_256, 184 * 43 * page_stride);
    assert!(slab_256 <= 256 * 1024 * 1024);
    assert_eq!(compute_swa_page_cache_capacity(0, 43, page_stride), (0, 0));

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Op {
        FenceCopyAfterMain,
        CopyRingToSlab(usize, usize),
        RecordSlotDone(u32),
        WaitMainOnSlotDone(u32),
        CopySlabToRing(usize, usize),
    }

    #[derive(Default)]
    struct MockSwaOps {
        ops: Vec<Op>,
    }

    impl SwaCopyOps<u32> for MockSwaOps {
        fn fence_copy_after_main(&mut self) -> dsv4_core::Result<()> {
            self.ops.push(Op::FenceCopyAfterMain);
            Ok(())
        }
        fn copy_ring_to_slab_async(&mut self, rp: usize, slot: usize) -> dsv4_core::Result<()> {
            self.ops.push(Op::CopyRingToSlab(rp, slot));
            Ok(())
        }
        fn record_slot_done_on_copy(&mut self, ev: u32) -> dsv4_core::Result<()> {
            self.ops.push(Op::RecordSlotDone(ev));
            Ok(())
        }
        fn wait_main_on_slot_done(&mut self, ev: u32) -> dsv4_core::Result<()> {
            self.ops.push(Op::WaitMainOnSlotDone(ev));
            Ok(())
        }
        fn copy_slab_to_ring_async(&mut self, slot: usize, rp: usize) -> dsv4_core::Result<()> {
            self.ops.push(Op::CopySlabToRing(slot, rp));
            Ok(())
        }
    }

    let cap = |ring_slot: usize, logical_block: usize, phys: u32, hash: u64| SwaPageCapture {
        swa_ring_slot: ring_slot,
        logical_block,
        phys_block: phys,
        block_hash: hash,
    };

    // 2. Bounded slab slot recycling (zero growth past capacity=4 across 50 unique captures).
    let mut recycle_cache = SwaPageCache::new(vec![10, 11, 12, 13], 32, 8);
    let mut recycle_ops = MockSwaOps::default();
    for i in 0..50u32 {
        let copied = recycle_cache
            .capture_batch(&[cap(0, i as usize, i, 0x1000 + u64::from(i))], &mut recycle_ops)
            .unwrap();
        assert_eq!(copied, 1);
    }
    let st = recycle_cache.stats();
    assert_eq!(st.capacity_pages, 4);
    assert_eq!(st.live_pages, 4);
    assert_eq!(st.peak_live_pages, 4);
    assert_eq!(st.captures_issued, 50);
    assert_eq!(st.slot_evictions, 46);
    assert!(!recycle_cache.contains((0, 0x1000)));
    for i in 46..50u32 {
        assert!(recycle_cache.contains((i, 0x1000 + u64::from(i))));
    }
    for op in &recycle_ops.ops {
        if let Op::CopyRingToSlab(_, slot) = op {
            assert!(*slot < 4, "all captures must recycle fixed slots 0..4");
        }
    }

    // 3. TP-lockstep sequential vs batched LRU equivalence (`[B]` then `[A]` == `[B, A]`).
    let mut rank0 = SwaPageCache::new(vec![1, 2, 3, 4], 32, 8);
    let mut rank1 = SwaPageCache::new(vec![1, 2, 3, 4], 32, 8);
    let mut ops0 = MockSwaOps::default();
    let mut ops1 = MockSwaOps::default();
    let a = cap(0, 0, 1, 0xA);
    let b = cap(0, 1, 2, 0xB);
    let c = cap(0, 2, 3, 0xC);
    rank0.capture_batch(&[a, c], &mut ops0).unwrap();
    rank1.capture_batch(&[a, c], &mut ops1).unwrap();
    // Rank 0 captures `[b]` then `[a]` across two entries; Rank 1 receives `[b, a]` in one batch.
    rank0.capture_batch(&[b], &mut ops0).unwrap();
    rank0.capture_batch(&[a], &mut ops0).unwrap();
    rank1.capture_batch(&[b, a], &mut ops1).unwrap();
    assert_eq!(rank0.lru_keys(), rank1.lru_keys());
    for &(phys, hash) in rank0.lru_keys() {
        assert_eq!(
            rank0.slot_for_key((phys, hash)),
            rank1.slot_for_key((phys, hash)),
            "TP ranks must agree on exact slab slot and LRU order"
        );
    }

    // 4. Async capture -> restore RAW sync + zero host sync + redundant-wait elision.
    let mut cache = SwaPageCache::new(vec![10, 11, 12, 13], 32, 8);
    let mut ops = MockSwaOps::default();
    assert_eq!(cache.capture_batch(&[cap(0, 3, 100, 0xAA)], &mut ops).unwrap(), 1);
    assert_eq!(
        ops.ops,
        vec![
            Op::FenceCopyAfterMain,
            Op::CopyRingToSlab(3, 0),
            Op::RecordSlotDone(10),
        ]
    );
    ops.ops.clear();

    // Restore into a different ring page (11): GPU-only RAW wait on event 10 once, then D2D copy.
    cache.restore_pages(&[((100, 0xAA), 11)], &mut ops).unwrap();
    assert_eq!(
        ops.ops,
        vec![Op::WaitMainOnSlotDone(10), Op::CopySlabToRing(0, 11)]
    );
    assert_eq!(cache.stats().raw_wait_events, 1);
    ops.ops.clear();

    // Second restore of same key on FIFO main_stream elides redundant wait.
    cache.restore_pages(&[((100, 0xAA), 12)], &mut ops).unwrap();
    assert_eq!(ops.ops, vec![Op::CopySlabToRing(0, 12)]);
    assert_eq!(cache.stats().raw_wait_events, 1);
    ops.ops.clear();

    // 5. WAR hazard guard: untouched decode ring page emits ZERO waits; immediate ring-slot reuse
    //    after `Finished` emits GPU-only `WaitMainOnSlotDone` BEFORE overwrite.
    assert_eq!(cache.capture_batch(&[cap(0, 0, 101, 0xBB)], &mut ops).unwrap(), 1);
    assert_eq!(
        ops.ops,
        vec![
            Op::FenceCopyAfterMain,
            Op::CopyRingToSlab(0, 1),
            Op::RecordSlotDone(11),
        ]
    );
    ops.ops.clear();

    // Decode step writing next ring page (1) has ZERO pending capture -> zero wait_event overhead!
    cache.wait_before_ring_write(1, &mut ops).unwrap();
    assert!(ops.ops.is_empty());

    // Sequence finishes & new request immediately reuses ring page 0 -> GPU-only WAR wait emitted!
    cache.wait_before_ring_write(0, &mut ops).unwrap();
    assert_eq!(ops.ops, vec![Op::WaitMainOnSlotDone(11)]);
    assert_eq!(cache.stats().war_wait_events, 1);
    ops.ops.clear();

    // Subsequent write to ring page 0 is already cleared -> zero extra waits.
    cache.wait_before_ring_write(0, &mut ops).unwrap();
    assert!(ops.ops.is_empty());

    // 6. Recycled slot WAR soundness + slab-slot WAW/WAR safety after prior restore:
    //    Capture ring page 5 into slot 2 (ev 12), evict slot 2 via 4 more captures, then write rp 5.
    assert_eq!(cache.capture_batch(&[cap(0, 5, 102, 0xCC)], &mut ops).unwrap(), 1);
    let slot_p2 = cache.slot_for_key((102, 0xCC)).unwrap();
    assert_eq!(slot_p2, 2);
    ops.ops.clear();
    // Fill remaining slot 3 and force eviction of LRU slots including slot 2.
    for k in 0..5u32 {
        cache
            .capture_batch(&[cap(1, k as usize, 200 + k, 0x2000 + u64::from(k))], &mut ops)
            .unwrap();
    }
    // Every new capture batch fenced copy_stream after main_stream before reusing any evicted slot.
    assert!(matches!(ops.ops.first(), Some(Op::FenceCopyAfterMain)));
    ops.ops.clear();
    // Writing ring page 5 STILL waits conservatively on slot 2's event (12) on FIFO copy_stream.
    cache.wait_before_ring_write(5, &mut ops).unwrap();
    assert_eq!(ops.ops, vec![Op::WaitMainOnSlotDone(12)]);
    ops.ops.clear();

    // 7. Atomic restore validation: missing second page fails with ZERO GPU ops emitted.
    let present = cache.lru_keys()[0];
    assert!(cache
        .restore_pages(&[(present, 1), ((9999, 0xDEAD), 2)], &mut ops)
        .is_err());
    assert!(ops.ops.is_empty());

    // 8. Zero-capacity cache cleanly disables captures without error.
    let mut disabled = SwaPageCache::<u32>::new(Vec::new(), 32, 8);
    assert_eq!(disabled.capture_batch(&[cap(0, 0, 1, 0x1)], &mut ops).unwrap(), 0);
    assert!(ops.ops.is_empty());
    assert!(disabled.is_empty());
}

#[test]
fn v4_flash_c128_prefix_cache_hits_on_odd_shared_blocks_and_system_junction() {
    let mut model = sample_v4_flash_model_config(4);
    model.model_type = Some("deepseek_v4".to_owned());
    model.compress_ratios = vec![128; 4];
    model.kv_source_layer_ids = vec![0];
    model.sliding_window = 128;

    let engine_cfg = EngineConfig {
        model_dir: PathBuf::from("mock-v4-flash"),
        max_model_len: 16384,
        max_num_seqs: 8,
        kv_cache_budget_bytes: 2 * 1024 * 1024 * 1024,
        ..EngineConfig::default()
    };

    let mut sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 0);
    sched_cfg.batch_prefill_enabled = true;
    sched_cfg.prefill_chunk_size = 4096;

    let kv = KvCacheManager::from_configs(&model, &engine_cfg).unwrap();
    let metrics = Arc::new(MetricsRegistry::new());
    let mut sched = Scheduler::new(sched_cfg, kv, metrics);

    // 1) Phase 1: 4096-token prompt (64 blocks, even) -> must capture 4 SWA pages (blocks 60..64)
    //    so a Phase 2 sharing 63 blocks (odd, popped to 62 by `is_v4_c128()`) finds both [60, 61].
    let mut swa_store: std::collections::HashSet<(u32, u64)> = std::collections::HashSet::new();
    let prompt_1: Vec<u32> = (0..4096).map(|i| (i % 500) as u32 + 10).collect();
    let (tx1, _rx1) = mpsc::unbounded_channel();
    let id1 = sched
        .enqueue(
            mock_generate_request("p1", prompt_1.clone(), 8),
            tx1,
        )
        .unwrap();
    let p1 = sched.prepare_next_step().unwrap();
    assert_eq!(p1.entries[0].prefill_swa_captures.len(), 4);
    for cap in &p1.entries[0].prefill_swa_captures {
        swa_store.insert((cap.phys_block, cap.block_hash));
    }
    sched.running_seq_mut(id1).unwrap().prefill_cursor = 4096;
    sched.commit_prefill_chunk_kv(id1, 4096).unwrap();
    sched.finish_sequence(id1, true);

    let mut prompt_2 = prompt_1[..63 * 64].to_vec();
    prompt_2.extend(vec![999u32; 2048]);
    let (tx2, _rx2) = mpsc::unbounded_channel();
    let id2 = sched
        .enqueue(
            mock_generate_request("p2", prompt_2, 8),
            tx2,
        )
        .unwrap();
    let p2 = sched
        .prepare_next_step_with_swa_hash_cap(&|matched| {
            Some(dsv4_model::verify_swa_page_chain(
                matched,
                128,
                64,
                |phys, hash| swa_store.contains(&(phys, hash)),
            ))
        })
        .unwrap();
    assert_eq!(p2.entries[0].cached_tokens, 62 * 64);
    assert_eq!(p2.entries[0].start_pos, 62 * 64);
    sched.finish_sequence(id2, true);

    // 2) System junction anchor at 4096 inside a 6144-token prompt
    //    must capture SWA pages [62, 63] on the chunk ending at 4096.
    let prompt_3: Vec<u32> = (0..6144).map(|i| (i % 700) as u32 + 100).collect();
    let (tx3, _rx3) = mpsc::unbounded_channel();
    let id3 = sched
        .enqueue(
            GenerateRequest {
                request_id: "p3-junction".to_owned(),
                prompt_tokens: prompt_3,
                max_tokens: 8,
                prefix_junction_anchors: vec![4096],
                ..GenerateRequest::default()
            },
            tx3,
        )
        .unwrap();
    let p3 = sched.prepare_next_step().unwrap();
    let cap_blks: Vec<usize> = p3.entries[0]
        .prefill_swa_captures
        .iter()
        .map(|c| c.logical_block)
        .collect();
    assert_eq!(cap_blks, vec![62, 63]);
    sched.finish_sequence(id3, true);
}
