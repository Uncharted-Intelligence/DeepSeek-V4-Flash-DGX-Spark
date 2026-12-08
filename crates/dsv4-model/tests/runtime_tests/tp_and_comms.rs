// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn tp2_lockstep_engine_with_drafter_over_tcp_rendezvous() {
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rdv_addr = probe.local_addr().unwrap().to_string();
    drop(probe);

    let build_rank_engine = |tp_rank: usize, tp_channel: Arc<dyn TpControlChannel>| {
        let model = sample_v4_flash_model_config(4);
        let engine_cfg = EngineConfig {
            max_num_seqs: 4,
            kv_cache_budget_bytes: 256 * 1024 * 1024,
        ..mock_engine_config(2, tp_rank)
        };
        let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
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
        let comm = backends.comm;
        let tok: Arc<dyn ChatTokenizer> = Arc::new(MockTokenizer::new());
        // Emit 4 tokens before EOS while setting max_tokens = 3 to also verify exact post-cutoff metrics.
        let logits: Arc<dyn LogitsBackend> =
            Arc::new(MockLogitsModel::new(model.vocab_size, vec![7, 8, 11, 6, 1]));
        let engine = Dsv4Engine::new(
            pipe,
            Some(drafter),
            sched,
            tp_channel,
            tok,
            logits,
            Arc::clone(&metrics),
        );
        (engine, comm, metrics)
    };

    let rdv_r0 = rdv_addr.clone();
    let h0 = std::thread::spawn(move || {
        let ch0: Arc<dyn TpControlChannel> =
            Arc::new(TcpRendezvousChannel::connect(2, 0, &rdv_r0).unwrap());
        let (mut eng0, comm0, metrics0) = build_rank_engine(0, ch0);
        let (tx, mut rx) = mpsc::unbounded_channel();
        eng0.enqueue(
            GenerateRequest {
                request_id: "tp2-req".to_owned(),
                prompt_tokens: vec![0, 12, 13, 5],
                max_tokens: 3, // stops mid-speculative-batch!
                temperature: 0.0,
                ..GenerateRequest::default()
            },
            tx,
        )
        .unwrap();
        let mut steps = 0usize;
        let mut draft_steps = 0usize;
        while let Some(sum) = eng0.step_once().unwrap() {
            steps += 1;
            if sum.draft_reqs_executed > 0 {
                draft_steps += 1;
            }
        }
        eng0.signal_tp_shutdown().unwrap();

        let mut ids = Vec::new();
        while let Ok(item) = rx.try_recv() {
            ids.push(item.unwrap().token_id);
        }
        assert_eq!(ids, vec![7, 8, 11]);
        assert_eq!(metrics0.generation_tokens_total.load(Ordering::Relaxed), 3);
        (
            steps,
            draft_steps,
            comm0.all_reduces.load(Ordering::Relaxed),
            comm0.all_gathers.load(Ordering::Relaxed),
        )
    });

    let ch1: Arc<dyn TpControlChannel> = Arc::new(loop {
        match TcpRendezvousChannel::connect(2, 1, &rdv_addr) {
            Ok(c) => break c,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
    });
    let (mut eng1, comm1, _) = build_rank_engine(1, ch1);
    let mut r1_steps = 0usize;
    let mut r1_draft_steps = 0usize;
    while let Some(sum) = eng1.step_once().unwrap() {
        r1_steps += 1;
        if sum.draft_reqs_executed > 0 {
            r1_draft_steps += 1;
        }
    }
    let (r0_steps, r0_draft_steps, r0_ars, r0_ags) = h0.join().unwrap();
    assert_eq!(r0_steps, r1_steps);
    assert_eq!(r0_draft_steps, r1_draft_steps);
    assert!(r0_draft_steps >= 1);
    assert_eq!(r0_ars, comm1.all_reduces.load(Ordering::Relaxed));
    assert_eq!(r0_ags, comm1.all_gathers.load(Ordering::Relaxed));
}

#[test]
fn tp_tcp_sync_min_usize_asymmetric_delay_and_fadvise_model_dir() {
    use std::time::{Duration, Instant};

    // 1. InMemoryTpChannel bidirectional `sync_min_usize` + `barrier`.
    let hub = InMemoryTpHub::new(2).unwrap();
    let im0 = hub.rank_channel(0).unwrap();
    let im1 = hub.rank_channel(1).unwrap();
    let t_im1 = std::thread::spawn(move || {
        let v = im1.sync_min_usize(9_216).unwrap();
        im1.barrier().unwrap();
        v
    });
    let im0_v = im0.sync_min_usize(16_384).unwrap();
    im0.barrier().unwrap();
    let im1_v = t_im1.join().unwrap();
    assert_eq!(im0_v, 9_216);
    assert_eq!(im1_v, 9_216);

    // 2. Real loopback `TcpRendezvousChannel` with asymmetric arrival delay (simulating
    //    fast rank 1 vs slow rank 0 weight load): rank 1 MUST wait on TCP barrier without
    //    timing out or returning 0, both agree on min, and subsequent frames stay in sync.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rdv = probe.local_addr().unwrap().to_string();
    drop(probe);

    let rdv0 = rdv.clone();
    let h0 = std::thread::spawn(move || {
        let ch0 = TcpRendezvousChannel::connect(2, 0, &rdv0).unwrap();
        // Simulate slower rank-0 weight loading (120ms after rank 1 enters barrier).
        std::thread::sleep(Duration::from_millis(120));
        let agreed = ch0.sync_min_usize(12_000).unwrap();
        ch0.barrier().unwrap();
        let _ = ch0.broadcast_step_plan(None).unwrap();
        agreed
    });
    let ch1 = loop {
        match TcpRendezvousChannel::connect(2, 1, &rdv) {
            Ok(c) => break c,
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let t0 = Instant::now();
    let r1_agreed = ch1.sync_min_usize(16_384).unwrap();
    let waited = t0.elapsed();
    ch1.barrier().unwrap();
    assert!(ch1.broadcast_step_plan(None).unwrap().is_none());
    let r0_agreed = h0.join().unwrap();
    assert_eq!(r0_agreed, 12_000);
    assert_eq!(r1_agreed, 12_000);
    assert!(
        waited >= Duration::from_millis(80),
        "rank 1 must block until rank 0 arrives at TCP barrier (waited {waited:?})"
    );

    // 3. Peer abort before barrier fails loudly with Err (never hangs or silently returns 0).
    let probe2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rdv2 = probe2.local_addr().unwrap().to_string();
    drop(probe2);
    let rdv2_0 = rdv2.clone();
    let h_drop = std::thread::spawn(move || {
        let ch0 = TcpRendezvousChannel::connect(2, 0, &rdv2_0).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        drop(ch0); // simulates rank 0 failing before KV sizing
    });
    let ch1_drop = loop {
        match TcpRendezvousChannel::connect(2, 1, &rdv2) {
            Ok(c) => break c,
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    assert!(ch1_drop.sync_min_usize(16_384).is_err());
    h_drop.join().unwrap();

    // 4. `advise_dontneed_model_dir` safely advises regular non-empty files and ignores dirs/empty/missing.
    let tmp = std::env::temp_dir().join(format!("dsv4_fadvise_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("subdir")).unwrap();
    std::fs::write(tmp.join("shard-a.safetensors"), vec![1u8; 4096]).unwrap();
    std::fs::write(tmp.join(".hidden-tmp"), vec![2u8; 4096]).unwrap();
    std::fs::write(tmp.join("empty"), b"").unwrap();
    let advised = dsv4_model::advise_dontneed_model_dir(&tmp);
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    assert_eq!(advised, 2);
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    assert_eq!(advised, 0);
    assert_eq!(
        dsv4_model::advise_dontneed_model_dir(&tmp.join("nonexistent")),
        0
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn pr1252_tcp_rendezvous_rejects_bad_magic_and_oversized_frame() {
    use std::io::Write;
    use std::net::TcpListener;
    use dsv4_model::{MAX_TP_FRAME_BYTES, TP_FRAME_MAGIC};

    // Case A: Bad magic prefix must fail immediately.
    let listener_a = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_a = listener_a.local_addr().unwrap().to_string();
    let srv_a = std::thread::spawn(move || {
        let (mut sock, _) = listener_a.accept().unwrap();
        let mut hdr = [0u8; 8];
        hdr[..4].copy_from_slice(b"NOPE");
        hdr[4..8].copy_from_slice(&4u32.to_le_bytes());
        sock.write_all(&hdr).unwrap();
        sock.write_all(b"null").unwrap();
    });
    let worker_a = TcpRendezvousChannel::connect(2, 1, &addr_a).unwrap();
    let err_a = worker_a.broadcast_step_plan(None).unwrap_err().to_string();
    assert!(err_a.contains("magic"), "expected magic error, got: {err_a}");
    srv_a.join().unwrap();

    // Case B: Oversized length (> MAX_TP_FRAME_BYTES = 64 MiB) must fail BEFORE allocation.
    let listener_b = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_b = listener_b.local_addr().unwrap().to_string();
    let srv_b = std::thread::spawn(move || {
        let (mut sock, _) = listener_b.accept().unwrap();
        let mut hdr = [0u8; 8];
        hdr[..4].copy_from_slice(&TP_FRAME_MAGIC);
        hdr[4..8].copy_from_slice(&((MAX_TP_FRAME_BYTES as u32) + 1).to_le_bytes());
        sock.write_all(&hdr).unwrap();
    });
    let worker_b = TcpRendezvousChannel::connect(2, 1, &addr_b).unwrap();
    let err_b = worker_b.broadcast_step_plan(None).unwrap_err().to_string();
    assert!(
        err_b.contains("MAX_TP_FRAME_BYTES"),
        "expected oversized length error, got: {err_b}"
    );
    srv_b.join().unwrap();
}
