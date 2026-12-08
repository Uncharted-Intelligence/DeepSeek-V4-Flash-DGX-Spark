// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Unit, loopback, GPU parity, and microbenchmark tests for `v21` P5:
//! - Compact little-endian binary wire framing with lockstep delta `block_table` in `tp.rs`
//! - Single pinned UVA control slab (`PinnedControlSlab`) + incremental block-table sync in `live.rs`

use crate::arena::{ScratchArena, MARKOV_RANK};
use crate::live::{diff_block_table_range, diff_swa_block_table_range, PinnedControlSlab};
use crate::mock::{mock_engine_config, sample_v4_flash_model_config};
use crate::tp::{
    decode_tp_frame_binary, encode_tp_frame_binary, BlockTableDeltaCache, DraftSeqInput,
    StepKind, StepPlan, StepSeqEntry, SwaPageCapture, TcpRendezvousChannel, TpControlChannel,
    TpFrame,
};
use std::time::{Duration, Instant};
use dsv4_core::{DevicePtr, EngineConfig, SWA_PAGE_TOKENS};

fn make_seq_entry(
    seq_id: u64,
    num_blocks: usize,
    is_prefill: bool,
) -> StepSeqEntry {
    let block_table: Vec<u32> = (0..num_blocks)
        .map(|b| ((seq_id as u32).wrapping_mul(37).wrapping_add(b as u32 * 3)) % 16_000)
        .collect();
    let q_len = if is_prefill { 16 } else { 6 };
    let start_pos = num_blocks.saturating_sub(1) * SWA_PAGE_TOKENS;
    StepSeqEntry {
        seq_id,
        prompt_len: start_pos + q_len,
        cached_tokens: if is_prefill { 128 } else { 0 },
        start_pos,
        token_ids: (0..q_len).map(|i| 1000 + (i as u32) * 7).collect(),
        positions: (0..q_len).map(|i| (start_pos + i) as i64).collect(),
        seq_len: start_pos + q_len,
        swa_ring_slot: (seq_id as usize) % 8,
        block_table,
        cr1_slot_mapping: (0..q_len).map(|i| (start_pos + i) as i64).collect(),
        compressed_slot_mapping: (0..q_len).map(|i| if i % 2 == 0 { (i as i64) + 10 } else { -1 }).collect(),
        cached_block_hash: if is_prefill { Some(0x1122_3344_5566_7788) } else { None },
        cached_swa_block_hashes: if is_prefill {
            vec![0xAAAA_BBBB_CCCC_DDDD, 0x1234_5678_9ABC_DEF0]
        } else {
            Vec::new()
        },
        repeat_block_hash: if is_prefill { Some(0xDEAD_BEEF_CAFE_BABE) } else { None },
        full_block_hash: None,
        prefill_swa_captures: if is_prefill {
            vec![SwaPageCapture {
                swa_ring_slot: (seq_id as usize) % 8,
                logical_block: 1,
                phys_block: 77,
                block_hash: 0xFEED_FACE_1234_5678,
            }]
        } else {
            Vec::new()
        },
        is_prefill_final: !is_prefill,
        draft_tokens: if is_prefill { Vec::new() } else { vec![11, 22, 33, 44, 55] },
        verify_cap: if is_prefill { 0 } else { 5 },
        temperature: if seq_id % 2 == 0 { 0.0 } else { 0.65 },
        seed: if seq_id % 2 == 0 { None } else { Some(987_654_321) },
        logprobs: seq_id % 2 == 1,
        top_logprobs: if seq_id % 2 == 1 { 5 } else { 0 },
        prompt_logprobs: if is_prefill { Some(3) } else { None },
        ignore_eos: seq_id == 1,
        min_tokens: 0,
        max_tokens: 2048,
        generated_so_far: if is_prefill { 0 } else { 512 },
    }
}

fn make_decode_step_plan(step_id: u64, num_seqs: usize, num_blocks: usize) -> StepPlan {
    let entries: Vec<StepSeqEntry> = (0..num_seqs)
        .map(|i| {
            make_seq_entry(
                100 + i as u64,
                num_blocks,
                false,
                )
        })
        .collect();
    let total_toks: usize = entries.iter().map(|e| e.token_ids.len()).sum();
    StepPlan {
        step_id,
        kind: StepKind::DecodeVerify,
        entries,
        padding_mask: vec![0u8; total_toks],
        graph_bucket_rows: Some(total_toks.next_multiple_of(2).max(6)),
        yielded_long_prefill: false,
        pending_cow_copies: Vec::new(),
        pending_swa_captures: Vec::new(),
    }
}

#[test]
fn p5_tp_binary_roundtrip_all_variants_and_delta_modes() {
    let mut tx_cache = BlockTableDeltaCache::new();
    let mut rx_cache = BlockTableDeltaCache::new();
    let mut buf = Vec::new();

    let mut check_roundtrip = |frame: &TpFrame, tx: &mut BlockTableDeltaCache, rx: &mut BlockTableDeltaCache| -> usize {
        buf.clear();
        encode_tp_frame_binary(frame, tx, &mut buf).unwrap();
        let decoded = decode_tp_frame_binary(&buf, rx).unwrap();
        assert_eq!(&decoded, frame);
        buf.len()
    };

    // 1. All scalar / non-StepPlan variants.
    check_roundtrip(&TpFrame::DraftReqs(0), &mut tx_cache, &mut rx_cache);
    check_roundtrip(&TpFrame::DraftReqs(8), &mut tx_cache, &mut rx_cache);
    check_roundtrip(&TpFrame::Caps(vec![5, 3, 0, -1, 4]), &mut tx_cache, &mut rx_cache);
    check_roundtrip(&TpFrame::SyncScalarUp(16_384), &mut tx_cache, &mut rx_cache);
    check_roundtrip(&TpFrame::SyncScalarDown(12_000), &mut tx_cache, &mut rx_cache);
    check_roundtrip(
        &TpFrame::DraftPlan(vec![
            DraftSeqInput {
                seq_id: 100,
                swa_ring_slot: 0,
                anchor_token: 4242,
                anchor_pos: 244_000,
                temperature: 0.0,
                seed: None,
                draft_width: 5,
            },
            DraftSeqInput {
                seq_id: 101,
                swa_ring_slot: 3,
                anchor_token: 9999,
                anchor_pos: 12_345,
                temperature: 0.75,
                seed: Some(0xABCD_EF01_2345_6789),
                draft_width: 2,
            },
        ]),
        &mut tx_cache,
        &mut rx_cache,
    );

    // 2. PrefillChunk covering CoW, SwaPageCapture, and multiple entries.
    let prefill_plan = StepPlan {
        step_id: 1,
        kind: StepKind::PrefillChunk,
        entries: vec![
            make_seq_entry(1, 4, true),
            make_seq_entry(2, 8, true),
            make_seq_entry(3, 12, true),
        ],
        padding_mask: vec![0; 48],
        graph_bucket_rows: None,
        yielded_long_prefill: true,
        pending_cow_copies: vec![(10, 20, 64), (30, 40, 32)],
        pending_swa_captures: vec![SwaPageCapture {
            swa_ring_slot: 2,
            logical_block: 7,
            phys_block: 99,
            block_hash: 0x0123_4567_89AB_CDEF,
        }],
    };
    check_roundtrip(
        &TpFrame::StepPlan(Some(prefill_plan)),
        &mut tx_cache,
        &mut rx_cache,
    );

    // 3. 244K-context (3,840 blocks) decode sequence exercising FULL -> UNCHANGED -> APPEND -> PATCH -> TRUNC -> FULL.
    let mut decode_plan = make_decode_step_plan(10, 1, 3_840);
    let full_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(full_bytes > 15_000, "initial 3840-block FULL frame should exceed 15 KiB, got {full_bytes}");

    // Steady-state UNCHANGED (63/64 steps): 1-byte delta!
    decode_plan.step_id = 11;
    let unchanged_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(
        unchanged_bytes < 512,
        "UNCHANGED 244K StepPlan must be < 512 B (got {unchanged_bytes} B vs full {full_bytes} B)"
    );
    assert_eq!(full_bytes - unchanged_bytes, 4 + 3_840 * 4);

    // +1 block APPEND (1/64 steps): 9-byte delta (+8 B vs UNCHANGED)!
    decode_plan.step_id = 12;
    decode_plan.entries[0].block_table.push(15_999);
    let append_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(
        append_bytes < 512,
        "APPEND +1 block 244K StepPlan must be < 512 B (got {append_bytes} B)"
    );
    assert_eq!(append_bytes, unchanged_bytes + 8);

    // CoW single-block PATCH + 1 appended block simultaneously (+20 B vs UNCHANGED)!
    decode_plan.step_id = 13;
    decode_plan.entries[0].block_table[1_234] = 14_321;
    decode_plan.entries[0].block_table.push(15_998);
    let patch_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(
        patch_bytes < 512,
        "PATCH (1 CoW + 1 append) 244K StepPlan must be < 512 B (got {patch_bytes} B)"
    );
    assert_eq!(patch_bytes, unchanged_bytes + 20);

    // Prefix truncation + 1 CoW edit via PATCH (+16 B vs UNCHANGED)!
    decode_plan.step_id = 14;
    decode_plan.entries[0].block_table.truncate(2_000);
    decode_plan.entries[0].block_table[500] = 7_777;
    let trunc_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(trunc_bytes < 512, "truncation PATCH must stay compact, got {trunc_bytes}");
    assert_eq!(trunc_bytes, unchanged_bytes + 16);

    // Full replacement (> 1/3 blocks changed -> falls back cleanly to FULL).
    decode_plan.step_id = 15;
    for (idx, blk) in decode_plan.entries[0].block_table.iter_mut().enumerate() {
        *blk = (idx as u32).wrapping_mul(11) + 5;
    }
    let fallback_bytes = check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan.clone())),
        &mut tx_cache,
        &mut rx_cache,
    );
    assert!(fallback_bytes > 8_000, "full rewrite should fall back to FULL, got {fallback_bytes}");

    // 4. LRU capacity eviction (> 64 distinct seq_ids) stays lockstep-exact on both sides.
    for s in 1_000u64..1_080u64 {
        let mut p = make_decode_step_plan(s, 1, 8);
        p.entries[0].seq_id = s;
        check_roundtrip(&TpFrame::StepPlan(Some(p)), &mut tx_cache, &mut rx_cache);
    }
    // Re-sending evicted seq_id 100 must cleanly re-encode as FULL without error.
    decode_plan.step_id = 999;
    check_roundtrip(
        &TpFrame::StepPlan(Some(decode_plan)),
        &mut tx_cache,
        &mut rx_cache,
    );

    // 5. StepPlan(None) clears both caches cleanly.
    check_roundtrip(&TpFrame::StepPlan(None), &mut tx_cache, &mut rx_cache);
}

#[test]
fn p5_tp_binary_rejects_corrupt_truncated_and_oversized_inputs() {
    let mut tx = BlockTableDeltaCache::new();
    let mut rx = BlockTableDeltaCache::new();
    let plan = make_decode_step_plan(7, 2, 16);
    let mut encoded = Vec::new();
    encode_tp_frame_binary(&TpFrame::StepPlan(Some(plan)), &mut tx, &mut encoded).unwrap();

    // Every strict prefix must fail with Err and NEVER panic.
    for trunc_len in 0..encoded.len() {
        let mut fresh_rx = BlockTableDeltaCache::new();
        assert!(
            decode_tp_frame_binary(&encoded[..trunc_len], &mut fresh_rx).is_err(),
            "truncated prefix len {trunc_len}/{} must return Err",
            encoded.len()
        );
    }

    // Trailing unexpected byte must fail.
    let mut with_trailing = encoded.clone();
    with_trailing.push(0xAA);
    assert!(decode_tp_frame_binary(&with_trailing, &mut BlockTableDeltaCache::new()).is_err());

    // Wrong wire version must fail.
    let mut bad_ver = encoded.clone();
    bad_ver[0] = 99;
    assert!(decode_tp_frame_binary(&bad_ver, &mut rx).is_err());

    // Unknown frame tag must fail.
    assert!(decode_tp_frame_binary(&[1, 99], &mut rx).is_err());

    // Malformed Caps claiming u32::MAX elements must fail BEFORE allocation (no OOM).
    let mut oom_caps = vec![1u8, 3u8]; // version=1, TAG_CAPS=3
    oom_caps.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_tp_frame_binary(&oom_caps, &mut rx).is_err());

    // Uncached BT_MODE_UNCHANGED must fail cleanly.
    let mut tx2 = BlockTableDeltaCache::new();
    let plan2 = make_decode_step_plan(1, 1, 8);
    let mut step1 = Vec::new();
    encode_tp_frame_binary(&TpFrame::StepPlan(Some(plan2.clone())), &mut tx2, &mut step1).unwrap();
    let mut step2 = Vec::new();
    encode_tp_frame_binary(&TpFrame::StepPlan(Some(plan2)), &mut tx2, &mut step2).unwrap();
    // Decoding step2 (BT_MODE_UNCHANGED) against an empty rx cache must error cleanly.
    let err = decode_tp_frame_binary(&step2, &mut BlockTableDeltaCache::new())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("BT_MODE_UNCHANGED"),
        "expected uncached delta error, got: {err}"
    );
}

#[test]
fn p5_tcp_rendezvous_loopback_multi_step_delta_tp2() {
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let rdv = probe.local_addr().unwrap().to_string();
    drop(probe);

    let p_prefill = StepPlan {
        step_id: 1,
        kind: StepKind::PrefillChunk,
        entries: vec![make_seq_entry(500, 64, true)],
        padding_mask: vec![0; 16],
        graph_bucket_rows: None,
        yielded_long_prefill: false,
        pending_cow_copies: vec![(1, 2, 64)],
        pending_swa_captures: Vec::new(),
    };
    let mut p_dec0 = make_decode_step_plan(2, 4, 3_840);
    let mut p_dec1 = p_dec0.clone();
    p_dec1.step_id = 3; // 100% unchanged 4x 3,840 blocks!
    let mut p_dec2 = p_dec1.clone();
    p_dec2.step_id = 4;
    p_dec2.entries[1].block_table.push(15_111); // append +1
    p_dec2.entries[2].block_table[777] = 15_222; // CoW patch
    p_dec0.entries[0].temperature = 0.0;

    let draft_plan = vec![
        DraftSeqInput {
            seq_id: 100,
            swa_ring_slot: 0,
            anchor_token: 321,
            anchor_pos: 245_760,
            temperature: 0.0,
            seed: None,
            draft_width: 5,
        },
        DraftSeqInput {
            seq_id: 101,
            swa_ring_slot: 1,
            anchor_token: 654,
            anchor_pos: 245_760,
            temperature: 0.0,
            seed: None,
            draft_width: 3,
        },
    ];

    let plans_r0 = vec![p_prefill.clone(), p_dec0.clone(), p_dec1.clone(), p_dec2.clone()];
    let draft_r0 = draft_plan.clone();
    let rdv0 = rdv.clone();
    let h0 = std::thread::spawn(move || {
        let ch = TcpRendezvousChannel::connect(2, 0, &rdv0).unwrap();
        let min_v = ch.sync_min_usize(8_000).unwrap();
        assert_eq!(min_v, 6_000);
        for p in &plans_r0 {
            let echoed = ch.broadcast_step_plan(Some(p)).unwrap().unwrap();
            assert_eq!(&echoed, p);
        }
        assert_eq!(ch.broadcast_draft_reqs(2).unwrap(), 2);
        assert_eq!(ch.broadcast_draft_plan(&draft_r0).unwrap(), draft_r0);
        assert_eq!(ch.broadcast_caps(&[5, 3]).unwrap(), (vec![5, 3], 0));
        assert!(ch.broadcast_step_plan(None).unwrap().is_none());
    });

    let ch1 = loop {
        match TcpRendezvousChannel::connect(2, 1, &rdv) {
            Ok(c) => break c,
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    assert_eq!(ch1.sync_min_usize(6_000).unwrap(), 6_000);
    assert_eq!(ch1.broadcast_step_plan(None).unwrap().unwrap(), p_prefill);
    assert_eq!(ch1.broadcast_step_plan(None).unwrap().unwrap(), p_dec0);
    assert_eq!(ch1.broadcast_step_plan(None).unwrap().unwrap(), p_dec1);
    assert_eq!(ch1.broadcast_step_plan(None).unwrap().unwrap(), p_dec2);
    assert_eq!(ch1.broadcast_draft_reqs(0).unwrap(), 2);
    assert_eq!(ch1.broadcast_draft_plan(&[]).unwrap(), draft_plan);
    assert_eq!(ch1.broadcast_caps(&[4, 3]).unwrap(), (vec![5, 3], 1));
    assert!(ch1.broadcast_step_plan(None).unwrap().is_none());
    h0.join().unwrap();
}

#[test]
fn p5_block_table_delta_diff_helpers() {
    // 1. Compressed block table diffs.
    assert_eq!(diff_block_table_range(&[], &[10, 20, 30], 4096), Some((0, 3)));
    assert_eq!(diff_block_table_range(&[10, 20, 30], &[10, 20, 30], 4096), None);
    assert_eq!(diff_block_table_range(&[10, 20, 30], &[10, 20, 30, 40], 4096), Some((3, 4)));
    assert_eq!(diff_block_table_range(&[10, 20, 30, 40], &[10, 99, 30, 40], 4096), Some((1, 2)));
    assert_eq!(diff_block_table_range(&[10, 20, 30, 40], &[10, 99, 30, 88], 4096), Some((1, 4)));
    assert_eq!(diff_block_table_range(&[10, 20, 30, 40], &[10, 20], 4096), None);
    assert_eq!(diff_block_table_range(&[10, 20], &[10, 20, 30, 40], 2), None);
    assert_eq!(diff_block_table_range(&[], &[], 4096), None);

    // 2. SWA ring block table diffs.
    assert_eq!(diff_swa_block_table_range(usize::MAX, 0, 2, 4), Some((0, 4)));
    assert_eq!(diff_swa_block_table_range(2, 4, 2, 4), None);
    assert_eq!(diff_swa_block_table_range(2, 4, 2, 2), None);
    assert_eq!(diff_swa_block_table_range(2, 4, 2, 5), Some((4, 5)));
    assert_eq!(diff_swa_block_table_range(2, 5, 3, 2), Some((0, 2)));
    assert_eq!(diff_swa_block_table_range(2, 5, 3, 0), None);
}

#[test]
fn p5_cpu_bench_binary_vs_json_tp_framing() {
    let cases = [
        ("C1_4K", 1usize, 64usize),
        ("C1_244K", 1usize, 3_840usize),
        ("C4_244K", 4usize, 3_840usize),
        ("C8_244K", 8usize, 3_840usize),
    ];
    for (label, num_seqs, num_blocks) in cases {
        let plan = make_decode_step_plan(100, num_seqs, num_blocks);
        let frame = TpFrame::StepPlan(Some(plan));

        // Prime delta cache once (simulating step 0 before steady-state decode).
        let mut tx = BlockTableDeltaCache::new();
        let mut rx = BlockTableDeltaCache::new();
        let mut bin_buf = Vec::with_capacity(4096);
        encode_tp_frame_binary(&frame, &mut tx, &mut bin_buf).unwrap();
        let warm = decode_tp_frame_binary(&bin_buf, &mut rx).unwrap();
        assert_eq!(warm, frame);

        let iters = if num_seqs >= 4 { 40 } else { 100 };

        // Binary delta steady-state encode + decode.
        let t0 = Instant::now();
        let mut bin_bytes = 0usize;
        for _ in 0..iters {
            bin_buf.clear();
            encode_tp_frame_binary(&frame, &mut tx, &mut bin_buf).unwrap();
            bin_bytes = bin_buf.len();
            let dec = decode_tp_frame_binary(&bin_buf, &mut rx).unwrap();
            std::hint::black_box(dec);
        }
        let bin_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Baseline serde_json encode + decode.
        let t1 = Instant::now();
        let mut json_bytes = 0usize;
        for _ in 0..iters {
            let jb = serde_json::to_vec(&frame).unwrap();
            json_bytes = jb.len();
            let dec: TpFrame = serde_json::from_slice(&jb).unwrap();
            std::hint::black_box(dec);
        }
        let json_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "[P5 TP-Codec {label}] bin={bin_bytes} B ({bin_us:.2} us) vs json={json_bytes} B ({json_us:.2} us) | size={:.1}x smaller | speed={:.1}x faster",
            json_bytes as f64 / bin_bytes.max(1) as f64,
            json_us / bin_us.max(0.001)
        );
        if num_blocks >= 3_840 {
            assert!(
                bin_bytes * 40 < json_bytes,
                "{label}: binary delta ({bin_bytes} B) should be <2.5% (>40x smaller) of JSON ({json_bytes} B)"
            );
        }
    }
}

#[test]
fn gpu_p5_pinned_control_slab_bit_exact_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_p5_pinned_control_slab_bit_exact_parity (no CUDA device)");
        return;
    }
    dsv4_cuda::set_device(0).unwrap();

    let model = sample_v4_flash_model_config(4);
    let engine = EngineConfig {
        max_num_seqs: 8,
        max_model_len: 262_144,
        ..mock_engine_config(2, 0)
    };
    let max_rows = 2048usize;
    let max_spec = 5usize;
    let max_blocks_per_seq = engine.max_model_len.div_ceil(SWA_PAGE_TOKENS);

    let probe = ScratchArena::plan_with_verify_cap(
        &model,
        &engine,
        max_rows,
        max_spec,
        Some(24),
        DevicePtr(0x1000),
    )
    .unwrap();
    let dev_arena = dsv4_cuda::DeviceBuffer::alloc_zeroed(probe.device_bytes).unwrap();
    let arena = ScratchArena::plan_with_verify_cap(
        &model,
        &engine,
        max_rows,
        max_spec,
        Some(24),
        dev_arena.as_ptr(),
    )
    .unwrap();
    let stream = dsv4_cuda::CudaStream::create().unwrap();

    let mut slab =
        PinnedControlSlab::new(&arena, engine.tp_size, max_blocks_per_seq, model.sliding_window)
            .unwrap();
    eprintln!(
        "[P5 Slab] total pinned slab = {:.2} MiB (max_rows={}, max_reqs={}, max_blocks_per_seq={})",
        slab.total_bytes() as f64 / (1024.0 * 1024.0),
        arena.dims.max_rows,
        arena.dims.max_reqs,
        max_blocks_per_seq
    );

    // 1. Forward coalesced H2D across 8 iterations (wrapping the 4-slot ring twice without
    //    `mark_all_slots_complete`, verifying per-slot event fencing & payload preservation).
    let rows = 18usize;
    for iter in 0..8usize {
        let slot = slab.acquire_h2d_slot().unwrap();
        {
            let views = slab.slot_views_mut(slot);
            for r in 0..rows {
                views.input_ids[r] = (iter as i64) * 10_000 + (r as i64) * 3 + 7;
                views.positions[r] = 240_000 + (iter as i64) * 5 + r as i64;
                views.padding_mask[r] = u8::from(r >= 15);
                views.token_to_req[r] = (r % 4) as i32;
                views.slot_mapping[r] = if r >= 15 { -1 } else { 500 + r as i64 };
                views.cr1_slot_mapping[r] = if r >= 15 { -1 } else { 9000 + r as i64 };
                views.cmp_slot_mapping[r] = if r >= 15 { -1 } else { 4500 + r as i64 };
            }
            for req in 0..=arena.dims.max_reqs {
                views.cu_seqlens_q[req] = (req * 4).min(15) as i32;
            }
            for req in 0..arena.dims.max_reqs {
                views.seq_lens[req] = if req < 4 { (240_000 + req * 100) as i32 } else { 0 };
            }
        }
        dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, slab.fwd_control_bytes(slot, rows), stream)
            .unwrap();
        slab.record_h2d_slot(slot, stream).unwrap();
    }
    stream.sync().unwrap();
    slab.mark_all_slots_complete();

    // Verify every one of the 12 device arrays from the final iteration (iter = 7: 7 % 3 == 1).
    let last_iter = 7usize;
    let read_i64 = |ptr: DevicePtr, n: usize| -> Vec<i64> {
        let mut out = vec![0i64; n];
        dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut out), ptr, stream).unwrap();
        stream.sync().unwrap();
        out
    };
    let read_i32 = |ptr: DevicePtr, n: usize| -> Vec<i32> {
        let mut out = vec![0i32; n];
        dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut out), ptr, stream).unwrap();
        stream.sync().unwrap();
        out
    };
    let read_u8 = |ptr: DevicePtr, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        dsv4_cuda::memcpy_d2h_async(&mut out, ptr, stream).unwrap();
        stream.sync().unwrap();
        out
    };

    let got_ids = read_i64(arena.inputs.input_ids, rows);
    let got_pos = read_i64(arena.inputs.positions, rows);
    let got_pad = read_u8(arena.inputs.padding_mask, rows);
    let got_cu = read_i32(arena.inputs.cu_seqlens_q, arena.dims.max_reqs + 1);
    let got_seq = read_i32(arena.inputs.seq_lens, arena.dims.max_reqs);
    let got_t2r = read_i32(arena.inputs.token_to_req, rows);
    let got_swa_sm = read_i64(arena.inputs.slot_mapping, rows);
    let got_cr1_sm = read_i64(arena.inputs.cr1_slot_mapping, rows);
    let got_cmp_sm = read_i64(arena.inputs.compressed_slot_mapping, rows);

    for r in 0..rows {
        assert_eq!(got_ids[r], (last_iter as i64) * 10_000 + (r as i64) * 3 + 7);
        assert_eq!(got_pos[r], 240_000 + (last_iter as i64) * 5 + r as i64);
        assert_eq!(got_pad[r], u8::from(r >= 15));
        assert_eq!(got_t2r[r], (r % 4) as i32);
        assert_eq!(got_swa_sm[r], if r >= 15 { -1 } else { 500 + r as i64 });
        assert_eq!(got_cr1_sm[r], if r >= 15 { -1 } else { 9000 + r as i64 });
        assert_eq!(got_cmp_sm[r], if r >= 15 { -1 } else { 4500 + r as i64 });
    }
    assert_eq!(got_cu[0], 0);
    assert_eq!(got_cu[arena.dims.max_reqs], 15);
    assert_eq!(got_seq[0], 240_000);
    assert_eq!(got_seq[7], 0);

    // 2. Draft coalesced H2D (2 calls: step control + draft_markov_embed..draft_req_row_offsets).
    let d_reqs = 4usize;
    let d_rows = 16usize;
    let slot = slab.acquire_h2d_slot().unwrap();
    {
        let views = slab.slot_views_mut(slot);
        for r in 0..d_rows {
            views.input_ids[r] = 77_000 + r as i64;
            views.positions[r] = 55_000 + r as i64;
            views.padding_mask[r] = 0;
            views.slot_mapping[r] = 300 + r as i64;
        }
        for req in 0..d_reqs {
            views.draft_anchor_tokens[req] = 8_000 + req as u32;
            views.draft_req_n_spec[req] = (5 - req) as i32;
            views.draft_req_row_offsets[req] = (req * 4) as i32;
            for k in 0..MARKOV_RANK {
                views.draft_markov_embed[req * MARKOV_RANK + k] = (req * 512 + k) as u16;
            }
        }
    }
    dsv4_cuda::memcpy_h2d_async(
        arena.inputs.input_ids,
        slab.draft_step_control_bytes(slot, d_rows),
        stream,
    )
    .unwrap();
    dsv4_cuda::memcpy_h2d_async(
        arena.draft.markov_embed,
        slab.draft_meta_bytes(slot, d_reqs),
        stream,
    )
    .unwrap();
    slab.record_h2d_slot(slot, stream).unwrap();
    stream.sync().unwrap();
    slab.mark_all_slots_complete();

    let mut got_emb = vec![0u16; d_reqs * MARKOV_RANK];
    dsv4_cuda::memcpy_d2h_async(
        bytemuck::cast_slice_mut(&mut got_emb),
        arena.draft.markov_embed,
        stream,
    )
    .unwrap();
    stream.sync().unwrap();
    for req in 0..d_reqs {
        for k in 0..MARKOV_RANK {
            assert_eq!(got_emb[req * MARKOV_RANK + k], (req * 512 + k) as u16);
        }
    }
    let got_anchors = read_i32(arena.draft.anchor_tokens, d_reqs);
    let got_nspec = read_i32(arena.draft.req_n_spec, d_reqs);
    let got_offs = read_i32(arena.draft.req_row_offsets, d_reqs);
    assert_eq!(got_anchors, vec![8000, 8001, 8002, 8003]);
    assert_eq!(got_nspec, vec![5, 4, 3, 2]);
    assert_eq!(got_offs, vec![0, 4, 8, 12]);

    // 3. Incremental 244K (3,840-block) compressed block table delta sync:
    //    step 0 full 3,840 -> step 1 unchanged (0 B) -> step 2 append +1 (4 B) -> step 3 CoW mid-replace (4 B).
    let mut cmp_shadow: Vec<i32> = Vec::new();
    let mut cur_bt: Vec<u32> = (0..3_840u32).map(|b| b * 2 + 1).collect();
    let sync_bt = |slab: &mut PinnedControlSlab, shadow: &mut Vec<i32>, cur: &[u32]| -> usize {
        let Some((lo, hi)) = diff_block_table_range(shadow, cur, max_blocks_per_seq) else {
            return 0;
        };
        let s = slab.acquire_h2d_slot().unwrap();
        {
            let views = slab.slot_views_mut(s);
            for b in lo..hi {
                views.cmp_bt[b] = cur[b] as i32;
            }
        }
        dsv4_cuda::memcpy_h2d_async(
            arena.inputs.compressed_block_tables.offset_bytes(lo * 4),
            slab.cmp_bt_slice_bytes(s, lo, hi - lo),
            stream,
        )
        .unwrap();
        slab.record_h2d_slot(s, stream).unwrap();
        if shadow.len() < hi {
            shadow.resize(hi, 0);
        }
        for b in lo..hi {
            shadow[b] = cur[b] as i32;
        }
        hi - lo
    };
    assert_eq!(sync_bt(&mut slab, &mut cmp_shadow, &cur_bt), 3_840);
    assert_eq!(sync_bt(&mut slab, &mut cmp_shadow, &cur_bt), 0);
    cur_bt.push(99_999);
    assert_eq!(sync_bt(&mut slab, &mut cmp_shadow, &cur_bt), 1);
    cur_bt[1_777] = 88_888;
    assert_eq!(sync_bt(&mut slab, &mut cmp_shadow, &cur_bt), 1);
    stream.sync().unwrap();
    slab.mark_all_slots_complete();

    let got_bt = read_i32(arena.inputs.compressed_block_tables, cur_bt.len());
    for (idx, &want) in cur_bt.iter().enumerate() {
        assert_eq!(got_bt[idx], want as i32, "block_table mismatch at {idx}");
    }

    // 4. Coalesced pinned D2H readbacks (argmax_out, draft_out_tokens + draft_out_log_q_max, markov_reduce).
    let want_argmax: Vec<i32> = (0..12).map(|i| 50_000 + i * 17).collect();
    dsv4_cuda::memcpy_h2d_async(arena.head.argmax_out, bytemuck::cast_slice(&want_argmax), stream)
        .unwrap();
    dsv4_cuda::memcpy_d2h_async(
        slab.argmax_rb_bytes_mut(want_argmax.len()).unwrap(),
        arena.head.argmax_out,
        stream,
    )
    .unwrap();
    stream.sync().unwrap();
    assert_eq!(slab.argmax_rb_slice(want_argmax.len()), want_argmax.as_slice());

    let total_slots = d_reqs * max_spec;
    let want_toks: Vec<u32> = (0..total_slots).map(|i| 1_234 + i as u32 * 9).collect();
    let want_logq: Vec<f32> = (0..total_slots).map(|i| -0.05 * (i as f32 + 1.0)).collect();
    dsv4_cuda::memcpy_h2d_async(
        arena.draft.out_tokens,
        bytemuck::cast_slice(&want_toks),
        stream,
    )
    .unwrap();
    dsv4_cuda::memcpy_h2d_async(
        arena.draft.out_log_q_max,
        bytemuck::cast_slice(&want_logq),
        stream,
    )
    .unwrap();
    dsv4_cuda::memcpy_d2h_async(
        slab.draft_out_rb_bytes_mut(total_slots).unwrap(),
        arena.draft.out_tokens,
        stream,
    )
    .unwrap();
    stream.sync().unwrap();
    let (rb_toks, rb_logq) = slab.draft_out_rb_slices(total_slots);
    assert_eq!(rb_toks, want_toks.as_slice());
    assert_eq!(rb_logq, want_logq.as_slice());

    let reduce_words = engine.tp_size * d_reqs * 4;
    let want_red: Vec<u32> = (0..reduce_words).map(|i| 0x1000_0000 + i as u32).collect();
    dsv4_cuda::memcpy_h2d_async(
        arena.draft.markov_reduce_gather,
        bytemuck::cast_slice(&want_red),
        stream,
    )
    .unwrap();
    dsv4_cuda::memcpy_d2h_async(
        slab.markov_reduce_rb_bytes_mut(reduce_words).unwrap(),
        arena.draft.markov_reduce_gather,
        stream,
    )
    .unwrap();
    stream.sync().unwrap();
    assert_eq!(slab.markov_reduce_rb_slice(reduce_words), want_red.as_slice());

    // 5. Opt-in GPU staging latency microbench (`DSV4_P5_BENCH=1`, test-only).
    if std::env::var("DSV4_P5_BENCH").is_ok() {
        let bench_cases = [
            ("C1_r6_steady", 1usize, 6usize, 5usize),
            ("C4_r24_steady", 4usize, 24usize, 20usize),
            ("C8_r24_steady", 8usize, 24usize, 24usize),
        ];
        let iters = 300usize;
        for (label, n_reqs, fwd_rows, drf_rows) in bench_cases {
            let bt_elems = n_reqs * max_blocks_per_seq;
            let h_ids = vec![1i64; fwd_rows];
            let h_pos = vec![240_000i64; fwd_rows];
            let h_pad = vec![0u8; fwd_rows];
            let h_t2r = vec![0i32; fwd_rows];
            let h_cu = vec![0i32; arena.dims.max_reqs + 1];
            let h_seq = vec![245_760i32; arena.dims.max_reqs];
            let h_sm = vec![0i64; fwd_rows];
            let h_bt = vec![1i32; bt_elems];
            let h_emb = vec![0u16; n_reqs * MARKOV_RANK];
            let h_anc = vec![1u32; n_reqs];
            let h_ns = vec![5i32; n_reqs];
            let h_ro = vec![0i32; n_reqs];
            let mut h_argmax = vec![0i32; fwd_rows];
            let mut h_dtok = vec![0u32; n_reqs * max_spec];
            let mut h_dlogq = vec![0.0f32; n_reqs * max_spec];

            // Warmup both paths.
            for _ in 0..20 {
                let s = slab.acquire_h2d_slot().unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, slab.fwd_control_bytes(s, fwd_rows), stream).unwrap();
                stream.sync().unwrap();
                slab.mark_all_slots_complete();
            }

            // Old pageable path: 11 fwd H2D + 1 argmax D2H + sync + 11 draft H2D + 2 draft D2H + sync.
            let t_old = Instant::now();
            for _ in 0..iters {
                dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, bytemuck::cast_slice(&h_ids), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.positions, bytemuck::cast_slice(&h_pos), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.padding_mask, &h_pad, stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.token_to_req, bytemuck::cast_slice(&h_t2r), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.cu_seqlens_q, bytemuck::cast_slice(&h_cu), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.seq_lens, bytemuck::cast_slice(&h_seq), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.slot_mapping, bytemuck::cast_slice(&h_sm), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.cr1_slot_mapping, bytemuck::cast_slice(&h_sm), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.compressed_slot_mapping, bytemuck::cast_slice(&h_sm), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.block_tables, bytemuck::cast_slice(&h_bt), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.compressed_block_tables, bytemuck::cast_slice(&h_bt), stream).unwrap();
                dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut h_argmax), arena.head.argmax_out, stream).unwrap();
                stream.sync().unwrap();

                dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, bytemuck::cast_slice(&h_ids[..drf_rows.min(fwd_rows)]), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.positions, bytemuck::cast_slice(&h_pos[..drf_rows.min(fwd_rows)]), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.padding_mask, &h_pad[..drf_rows.min(fwd_rows)], stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.cu_seqlens_q, bytemuck::cast_slice(&h_cu), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.seq_lens, bytemuck::cast_slice(&h_seq), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.slot_mapping, bytemuck::cast_slice(&h_sm[..drf_rows.min(fwd_rows)]), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.block_tables, bytemuck::cast_slice(&h_bt), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.draft.markov_embed, bytemuck::cast_slice(&h_emb), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.draft.anchor_tokens, bytemuck::cast_slice(&h_anc), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.draft.req_n_spec, bytemuck::cast_slice(&h_ns), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.draft.req_row_offsets, bytemuck::cast_slice(&h_ro), stream).unwrap();
                dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut h_dtok), arena.draft.out_tokens, stream).unwrap();
                dsv4_cuda::memcpy_d2h_async(bytemuck::cast_slice_mut(&mut h_dlogq), arena.draft.out_log_q_max, stream).unwrap();
                stream.sync().unwrap();
            }
            let old_us = t_old.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // New P5 pinned slab path: 1 fwd H2D + 1 argmax D2H + sync + 2 draft H2D + 1 draft D2H + sync.
            let t_new = Instant::now();
            for _ in 0..iters {
                let s0 = slab.acquire_h2d_slot().unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, slab.fwd_control_bytes(s0, fwd_rows), stream).unwrap();
                slab.record_h2d_slot(s0, stream).unwrap();
                dsv4_cuda::memcpy_d2h_async(slab.argmax_rb_bytes_mut(fwd_rows).unwrap(), arena.head.argmax_out, stream).unwrap();
                stream.sync().unwrap();
                slab.mark_all_slots_complete();

                let s1 = slab.acquire_h2d_slot().unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.inputs.input_ids, slab.draft_step_control_bytes(s1, drf_rows), stream).unwrap();
                dsv4_cuda::memcpy_h2d_async(arena.draft.markov_embed, slab.draft_meta_bytes(s1, n_reqs), stream).unwrap();
                slab.record_h2d_slot(s1, stream).unwrap();
                dsv4_cuda::memcpy_d2h_async(slab.draft_out_rb_bytes_mut(n_reqs * max_spec).unwrap(), arena.draft.out_tokens, stream).unwrap();
                stream.sync().unwrap();
                slab.mark_all_slots_complete();
            }
            let new_us = t_new.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "[P5 GPU-Stage {label}] old_pageable={old_us:.1} us vs new_pinned_slab={new_us:.1} us | delta={:+.1} us ({:.2}x faster)",
                new_us - old_us,
                old_us / new_us.max(0.001)
            );
        }
    }

    slab.destroy_events();
    stream.destroy().unwrap();
}
