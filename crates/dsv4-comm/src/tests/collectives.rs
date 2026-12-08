// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::{free_loopback_addr, DevBuf, OwnedStream, LOOPBACK_LOCK};
use crate::*;
use dsv4_core::{DType, EngineError};
use half::{bf16, f16};
use std::ffi::c_void;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

#[test]
fn noop_comm_all_gather_and_greedy_argmax_gpu() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping noop_comm_all_gather_and_greedy_argmax_gpu (no CUDA device)");
        return;
    }
    let comm = NoopComm;
    let stream = OwnedStream::new();

    // all_gather_bytes copies D2D cleanly.
    let src = DevBuf::new(256);
    let dst = DevBuf::new(256);
    let input: Vec<u8> = (0..256u32).map(|i| (i & 0xff) as u8).collect();
    src.upload(&input);
    comm.all_gather_bytes(stream.0, src.ptr, dst.ptr, 256).unwrap();
    stream.sync();
    assert_eq!(dst.download::<u8>(256), input);

    // broadcast_i32 is a no-op for root 0 and rejects root 1.
    comm.broadcast_i32(stream.0, src.ptr, 4, 0).unwrap();
    assert!(comm.broadcast_i32(stream.0, src.ptr, 4, 1).is_err());

    // greedy_argmax verifies max and lowest-index tie-breaking.
    let rows = 4usize;
    let local_vocab = 2048usize;
    let vocab_offset = 1000usize;
    let mut logits = vec![bf16::from_f32(-5.0); rows * local_vocab];
    logits[0 * local_vocab + 77] = bf16::from_f32(3.5);
    // Tie at row 1: indices 12 and 900 both equal 4.0 -> lowest index 12 wins.
    logits[1 * local_vocab + 900] = bf16::from_f32(4.0);
    logits[1 * local_vocab + 12] = bf16::from_f32(4.0);
    logits[2 * local_vocab + 2047] = bf16::from_f32(12.25);
    // Row 3: NaN ignored, finite value wins.
    logits[3 * local_vocab + 5] = bf16::NAN;
    logits[3 * local_vocab + 500] = bf16::from_f32(-1.0);

    let d_logits = DevBuf::new(logits.len() * 2);
    let d_out = DevBuf::new(rows * 4);
    d_logits.upload(&logits);
    comm.greedy_argmax(stream.0, d_logits.ptr, vocab_offset, local_vocab, rows, d_out.ptr)
        .unwrap();
    stream.sync();
    let got = d_out.download::<i32>(rows);
    assert_eq!(got, vec![1077, 1012, 3047, 1500]);
}

#[test]
fn roce_oneshot_dual_rail_loopback_collectives_and_quiescent_park() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 || discover_hcas(&[]).is_err() {
        eprintln!("skipping roce_oneshot_dual_rail_loopback_collectives_and_quiescent_park (no CUDA device / RoCE HCA)");
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let addr = free_loopback_addr();
    let hcas = discover_hcas(&[]).expect("need active RoCE HCAs on Spark");
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let barrier = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = 64 * 1024;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 5_000_000;
            // Distinct cores for the two loopback proxies in one process.
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm loopback init");
            let stream = OwnedStream::new();

            // 1. Deterministic BF16 all-reduce (5120 elements = DSV4 hidden_size).
            let n = 5120usize;
            let host_in: Vec<bf16> = (0..n)
                .map(|i| {
                    let base = ((i % 97) as f32 - 48.0) * 0.0625;
                    bf16::from_f32(if rank == 0 { base } else { base * 0.5 + 1.0 })
                })
                .collect();
            let d_ar = DevBuf::new(n * 2);
            d_ar.upload(&host_in);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar.ptr, n, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ar_out = d_ar.download::<bf16>(n);
            for i in 0..n {
                let r0 = bf16::from_f32(((i % 97) as f32 - 48.0) * 0.0625).to_f32();
                let r1 = bf16::from_f32((((i % 97) as f32 - 48.0) * 0.0625) * 0.5 + 1.0).to_f32();
                let expected = bf16::from_f32(r0 + r1);
                assert_eq!(
                    ar_out[i].to_bits(),
                    expected.to_bits(),
                    "rank {rank} BF16 AR mismatch at {i}"
                );
            }

            // 2. all_gather_bytes (both 16B-aligned and non-16B-aligned).
            let ag_len = 24usize;
            let ag_in: Vec<u8> = (0..ag_len).map(|i| ((rank * 100 + i) & 0xff) as u8).collect();
            let d_ag_in = DevBuf::new(ag_len);
            let d_ag_out = DevBuf::new(ag_len * 2);
            d_ag_in.upload(&ag_in);
            barrier_c.wait();
            comm.all_gather_bytes(stream.0, d_ag_in.ptr, d_ag_out.ptr, ag_len)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ag_out = d_ag_out.download::<u8>(ag_len * 2);
            for r in 0..2 {
                for i in 0..ag_len {
                    assert_eq!(ag_out[r * ag_len + i], ((r * 100 + i) & 0xff) as u8);
                }
            }

            // 3. broadcast_i32 from rank 0 (confgate verify cap).
            let d_cap = DevBuf::new(16);
            let init_cap = if rank == 0 { [3i32, 5, 1, 0] } else { [-1i32; 4] };
            d_cap.upload(&init_cap);
            barrier_c.wait();
            comm.broadcast_i32(stream.0, d_cap.ptr, 4, 0).unwrap();
            stream.sync();
            comm.check_health().unwrap();
            assert_eq!(d_cap.download::<i32>(4), vec![3, 5, 1, 0]);

            // 4. Rank-local greedy_argmax (8B/row fused multi-SM split-V RoCE argmax).
            // Use odd local_vocab=4103 (>= 2048 => splits=8) to cover multi-CTA split-V,
            // unaligned 16B row head/tail boundaries, and exact cross-rank tie-breaking.
            let rows = 6usize;
            let local_vocab = 4103usize;
            let vocab_offset = rank * local_vocab;
            let mut logits = vec![bf16::from_f32(-4.0); rows * local_vocab];
            // Row 0: rank 0 wins at global 55
            // Row 1: rank 1 wins at global 4103 + 3333 = 7436 (late split!)
            // Row 2: exact tie (7.5 on both ranks) -> lower global_id on rank 0 (2000) wins
            // Row 3..5: alternating winners across splits & last element (4102)
            if rank == 0 {
                logits[0 * local_vocab + 55] = bf16::from_f32(9.0);
                logits[1 * local_vocab + 10] = bf16::from_f32(2.0);
                logits[2 * local_vocab + 2000] = bf16::from_f32(7.5);
                logits[3 * local_vocab + 4102] = bf16::from_f32(5.0);
                logits[4 * local_vocab + 1] = bf16::from_f32(1.0);
                logits[5 * local_vocab + 400] = bf16::from_f32(6.25);
            } else {
                logits[0 * local_vocab + 12] = bf16::from_f32(8.5);
                logits[1 * local_vocab + 3333] = bf16::from_f32(11.0);
                logits[2 * local_vocab + 5] = bf16::from_f32(7.5);
                logits[3 * local_vocab + 2] = bf16::from_f32(4.5);
                logits[4 * local_vocab + 3777] = bf16::from_f32(12.0);
                logits[5 * local_vocab + 400] = bf16::from_f32(6.25);
            }
            let d_logits = DevBuf::new(logits.len() * 2);
            let d_toks = DevBuf::new(rows * 4);
            d_logits.upload(&logits);
            barrier_c.wait();
            comm.greedy_argmax(
                stream.0,
                d_logits.ptr,
                vocab_offset,
                local_vocab,
                rows,
                d_toks.ptr,
            )
            .unwrap();
            stream.sync();
            if let Err(e) = comm.check_health() {
                let peer = 1 - rank;
                panic!(
                    "rank {rank} step 4 health error: {e:?}; stats={:?}; ctrl={:?}; flags_s0=[{},{}]; flags_s1=[{},{}]",
                    comm.stats(),
                    comm.ctrl_snapshot(),
                    comm.flag_word(peer, 0, 0),
                    comm.flag_word(peer, 0, 1),
                    comm.flag_word(peer, 1, 0),
                    comm.flag_word(peer, 1, 1),
                );
            }
            assert_eq!(
                d_toks.download::<i32>(rows),
                vec![55, 4103 + 3333, 2000, 4102, 4103 + 3777, 400]
            );
            // Verify greedy_argmax rejects rows overflowing slot_bytes / argmax_max_rows.
            let over_rows = (comm.slot_bytes() / 8) + 1;
            let cap_err = comm
                .greedy_argmax(
                    stream.0,
                    d_logits.ptr,
                    vocab_offset,
                    local_vocab,
                    over_rows,
                    d_toks.ptr,
                )
                .unwrap_err();
            assert!(
                matches!(cap_err, EngineError::Capacity(_)),
                "expected Capacity error for rows={over_rows}, got {cap_err:?}"
            );

            // 5. F16 all-reduce + epilogue mailbox all-reduce + strided all-gather.
            let f16_n = 256usize;
            let f16_in: Vec<f16> = (0..f16_n)
                .map(|i| f16::from_f32((rank as f32 + 1.0) * ((i % 17) as f32 - 8.0) * 0.25))
                .collect();
            let d_f16 = DevBuf::new(f16_n * 2);
            d_f16.upload(&f16_in);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_f16.ptr, f16_n, DType::F16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let f16_out = d_f16.download::<f16>(f16_n);
            for i in 0..f16_n {
                let v0 = f16::from_f32(1.0 * ((i % 17) as f32 - 8.0) * 0.25).to_f32();
                let v1 = f16::from_f32(2.0 * ((i % 17) as f32 - 8.0) * 0.25).to_f32();
                assert_eq!(f16_out[i].to_bits(), f16::from_f32(v0 + v1).to_bits());
            }

            // Mailbox skip-stage all-reduce: write directly to send[slot], read reduced out.
            let mb_n = 128usize;
            let mb_in: Vec<bf16> = (0..mb_n)
                .map(|i| bf16::from_f32(if rank == 0 { i as f32 * 0.125 } else { -1.5 }))
                .collect();
            let d_mb_out = DevBuf::new(mb_n * 2);
            let mb_ptr = comm.next_mailbox_send_ptr().unwrap();
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_memcpy_h2d(
                        mb_ptr.0,
                        mb_in.as_ptr() as *const c_void,
                        mb_n * 2,
                    )
                },
                "mailbox_h2d",
            )
            .unwrap();
            barrier_c.wait();
            comm.all_reduce_from_mailbox(stream.0, d_mb_out.ptr, mb_n, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let mb_out = d_mb_out.download::<bf16>(mb_n);
            for i in 0..mb_n {
                let expected = bf16::from_f32(bf16::from_f32(i as f32 * 0.125).to_f32() - 1.5);
                assert_eq!(mb_out[i].to_bits(), expected.to_bits());
            }

            // Strided last-dim all-gather: 4 rows x 32B/row per rank -> 4 rows x 64B/row.
            let sg_rows = 4usize;
            let sg_row_bytes = 32usize;
            let sg_in: Vec<u8> = (0..sg_rows * sg_row_bytes)
                .map(|i| ((rank * 128 + i) & 0xff) as u8)
                .collect();
            let d_sg_in = DevBuf::new(sg_in.len());
            let d_sg_out = DevBuf::new(sg_in.len() * 2);
            d_sg_in.upload(&sg_in);
            barrier_c.wait();
            comm.all_gather_strided(
                stream.0,
                d_sg_in.ptr,
                d_sg_out.ptr,
                sg_in.len(),
                sg_row_bytes,
            )
            .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let sg_out = d_sg_out.download::<u8>(sg_in.len() * 2);
            for row in 0..sg_rows {
                for r in 0..2 {
                    for b in 0..sg_row_bytes {
                        let expected = ((r * 128 + row * sg_row_bytes + b) & 0xff) as u8;
                        let got = sg_out[(row * 2 + r) * sg_row_bytes + b];
                        assert_eq!(got, expected);
                    }
                }
            }

            // 6. Quiescent futex park & wake + subsequent collective still succeeds.
            comm.enter_quiescent_park(stream.0).unwrap();
            for _ in 0..200 {
                if comm.is_parked() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert!(comm.is_parked(), "rank {rank} proxy should park on futex");
            comm.wake_from_park();
            let d_f32 = DevBuf::new(64);
            let vals: Vec<f32> = (0..16).map(|i| (rank as f32 + 1.0) * (i as f32 + 0.5)).collect();
            d_f32.upload(&vals);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_f32.ptr, 16, DType::F32)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let post_wake = d_f32.download::<f32>(16);
            for i in 0..16 {
                let expected = 3.0 * (i as f32 + 0.5);
                assert!((post_wake[i] - expected).abs() < 1e-6);
            }

            // 7. CUDA Graph capture + 3x consecutive replay advancing device epoch with zero host intervention.
            let d_g_ar = DevBuf::new(64);
            let d_g_bcast = DevBuf::new(16);
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "graph_begin",
            )
            .unwrap();
            comm.all_reduce_inplace(stream.0, d_g_ar.ptr, 16, DType::F32)
                .unwrap();
            comm.broadcast_i32(stream.0, d_g_bcast.ptr, 4, 0).unwrap();
            let mut graph_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut graph_exec) },
                "graph_end",
            )
            .unwrap();

            for rep in 1..=3i32 {
                let ar_vals: Vec<f32> = (0..16)
                    .map(|i| (rep as f32) * (rank as f32 + 1.0) + (i as f32))
                    .collect();
                let bc_vals = if rank == 0 {
                    [rep * 10, rep * 10 + 1, rep * 10 + 2, rep * 10 + 3]
                } else {
                    [-99i32; 4]
                };
                d_g_ar.upload(&ar_vals);
                d_g_bcast.upload(&bc_vals);
                barrier_c.wait();
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(graph_exec, stream.0 .0) },
                    "graph_launch",
                )
                .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let got_ar = d_g_ar.download::<f32>(16);
                for i in 0..16 {
                    let expected = (rep as f32) * 3.0 + 2.0 * (i as f32);
                    assert!((got_ar[i] - expected).abs() < 1e-5, "rep={rep} i={i}");
                }
                assert_eq!(
                    d_g_bcast.download::<i32>(4),
                    vec![rep * 10, rep * 10 + 1, rep * 10 + 2, rep * 10 + 3]
                );
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(graph_exec) },
                "graph_destroy",
            )
            .unwrap();

            // Ensure both ranks finished receiving each other's final flag and proxy updated stats.
            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= 14 {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            let st = comm.stats();
            // 4 initial + 3 (f16, mailbox, strided) + 1 post-wake + 3*2 graph replays = 14 ops.
            assert_eq!(st.ops_posted, 14);
            if comm.hca_names().len() == 2 {
                assert!(st.per_hca_bytes[0] > 0 && st.per_hca_bytes[1] > 0);
            }
        }));
    }

    for h in handles {
        h.join().expect("RoCE loopback rank panicked");
    }
}

#[test]
fn roce_pipelined_4slot_20mb_allreduce_and_12mb_allgather_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 || discover_hcas(&[]).is_err() {
        eprintln!("skipping roce_pipelined_4slot_20mb_allreduce_and_12mb_allgather_parity (no CUDA device / RoCE HCA)");
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let addr = free_loopback_addr();
    let hcas = discover_hcas(&[]).expect("need active RoCE HCAs on Spark");
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let barrier = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            // Mirror live.rs:2096 (`chunk=2048` => 20.97 MiB AR, 16 MiB AG) and verify slot cap.
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = 2048 * 5120 * 2;
            cfg.max_gather_bytes = 16 * 1024 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm 4-slot init");
            assert_eq!(
                comm.slot_bytes(),
                DEFAULT_MAX_SLOT_BYTES,
                "slot_bytes should cap at 2 MiB to keep pinned UVA MR compact"
            );
            let stream = OwnedStream::new();

            // 1. Exact bit-for-bit 20.97 MiB (`2048 x 5120` BF16 = 10 x 2 MiB pipelined chunks) AR.
            let n2048 = 2048usize * 5120;
            let host_2048: Vec<bf16> = (0..n2048)
                .map(|i| {
                    let base = ((i % 131) as f32 - 65.0) * 0.03125;
                    bf16::from_f32(if rank == 0 { base } else { base * -0.5 + 0.75 })
                })
                .collect();
            let d_ar20 = DevBuf::new(n2048 * 2);
            d_ar20.upload(&host_2048);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar20.ptr, n2048, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let out_2048 = d_ar20.download::<bf16>(n2048);
            for i in (0..n2048).step_by(17) {
                let base = ((i % 131) as f32 - 65.0) * 0.03125;
                let r0 = bf16::from_f32(base).to_f32();
                let r1 = bf16::from_f32(base * -0.5 + 0.75).to_f32();
                assert_eq!(
                    out_2048[i].to_bits(),
                    bf16::from_f32(r0 + r1).to_bits(),
                    "rank {rank} 20.97MB pipelined BF16 AR mismatch at {i}"
                );
            }
            // Also verify chunk boundaries explicitly (first & last elements of all 10 chunks).
            let chunk_elems = DEFAULT_MAX_SLOT_BYTES / 2;
            for c in 0..10usize {
                for &idx in &[c * chunk_elems, (c + 1) * chunk_elems - 1] {
                    let base = ((idx % 131) as f32 - 65.0) * 0.03125;
                    let r0 = bf16::from_f32(base).to_f32();
                    let r1 = bf16::from_f32(base * -0.5 + 0.75).to_f32();
                    assert_eq!(out_2048[idx].to_bits(), bf16::from_f32(r0 + r1).to_bits());
                }
            }
            drop(d_ar20);

            // 2. Non-multiple-of-slot 5.24 MiB (`512 x 5120` BF16 = 2+2+1 MiB) + unaligned (2 MiB + 12 elems).
            let n512 = 512usize * 5120;
            let host_512: Vec<bf16> = (0..n512)
                .map(|i| bf16::from_f32(if rank == 0 { (i % 61) as f32 * 0.125 } else { -2.25 }))
                .collect();
            let d_ar5 = DevBuf::new(n512 * 2);
            d_ar5.upload(&host_512);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar5.ptr, n512, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let out_512 = d_ar5.download::<bf16>(n512);
            for &i in &[0, 1, chunk_elems - 1, chunk_elems, 2 * chunk_elems, n512 - 1] {
                let r0 = bf16::from_f32((i % 61) as f32 * 0.125).to_f32();
                assert_eq!(out_512[i].to_bits(), bf16::from_f32(r0 - 2.25).to_bits());
            }
            drop(d_ar5);

            let n_unaligned = chunk_elems + 12; // 2 MiB + 24 B (not 16B multiple!)
            let host_ua: Vec<bf16> = (0..n_unaligned)
                .map(|i| bf16::from_f32(if rank == 0 { (i % 29) as f32 * 0.25 } else { 1.5 }))
                .collect();
            let d_ua = DevBuf::new(n_unaligned * 2);
            d_ua.upload(&host_ua);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ua.ptr, n_unaligned, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let out_ua = d_ua.download::<bf16>(n_unaligned);
            for &i in &[0, chunk_elems - 1, chunk_elems, n_unaligned - 1] {
                let r0 = bf16::from_f32((i % 29) as f32 * 0.25).to_f32();
                assert_eq!(out_ua[i].to_bits(), bf16::from_f32(r0 + 1.5).to_bits());
            }
            drop(d_ua);

            // 3. Exact 12.58 MiB (`2048 x 3072` BF16 compressor/indexer AG = 6 x 2 MiB) + unaligned (2 MiB + 37 B) AG.
            let ag_payload_bytes = 2048usize * 3072 * 2;
            let ag_in: Vec<u8> = (0..ag_payload_bytes)
                .map(|i| ((rank * 173 + i * 7 + (i >> 12)) & 0xff) as u8)
                .collect();
            let d_ag_in = DevBuf::new(ag_payload_bytes);
            let d_ag_out = DevBuf::new(ag_payload_bytes * 2);
            d_ag_in.upload(&ag_in);
            barrier_c.wait();
            comm.all_gather_bytes(stream.0, d_ag_in.ptr, d_ag_out.ptr, ag_payload_bytes)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ag_out = d_ag_out.download::<u8>(ag_payload_bytes * 2);
            for r in 0..2usize {
                for i in (0..ag_payload_bytes).step_by(251) {
                    let exp = ((r * 173 + i * 7 + (i >> 12)) & 0xff) as u8;
                    assert_eq!(ag_out[r * ag_payload_bytes + i], exp, "V4 Flash AG mismatch r={r} i={i}");
                }
                let last = ag_payload_bytes - 1;
                let exp_last = ((r * 173 + last * 7 + (last >> 12)) & 0xff) as u8;
                assert_eq!(ag_out[r * ag_payload_bytes + last], exp_last);
            }
            drop(d_ag_in);
            drop(d_ag_out);

            let ag_odd = DEFAULT_MAX_SLOT_BYTES + 37;
            let ag_odd_in: Vec<u8> = (0..ag_odd)
                .map(|i| ((rank * 53 + i * 11) & 0xff) as u8)
                .collect();
            let d_ag_odd_in = DevBuf::new(ag_odd);
            let d_ag_odd_out = DevBuf::new(ag_odd * 2);
            d_ag_odd_in.upload(&ag_odd_in);
            barrier_c.wait();
            comm.all_gather_bytes(stream.0, d_ag_odd_in.ptr, d_ag_odd_out.ptr, ag_odd)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ag_odd_out = d_ag_odd_out.download::<u8>(ag_odd * 2);
            for r in 0..2usize {
                for &i in &[0, 15, DEFAULT_MAX_SLOT_BYTES - 1, DEFAULT_MAX_SLOT_BYTES, ag_odd - 1] {
                    let exp = ((r * 53 + i * 11) & 0xff) as u8;
                    assert_eq!(ag_odd_out[r * ag_odd + i], exp, "odd AG mismatch r={r} i={i}");
                }
            }
            drop(d_ag_odd_in);
            drop(d_ag_odd_out);

            // 3b. Strided last-dim all-gather matching ColumnParallel AG (`row_bytes = 12800 * 2 = 25600 B`):
            // - Single-shot decode/verify (`rows = 6` => 153.6 KiB <= 2 MiB slot)
            // - 4-slot pipelined prefill (`rows = 256` => 6.55 MiB > 2 MiB slot, crossing mid-row slot boundaries!)
            for &sg_rows in &[6usize, 256usize] {
                let sg_row_bytes = 25_600usize;
                let sg_send_bytes = sg_rows * sg_row_bytes;
                let sg_in: Vec<u8> = (0..sg_send_bytes)
                    .map(|i| {
                        let row = i / sg_row_bytes;
                        let col = i - row * sg_row_bytes;
                        ((rank * 131 + row * 17 + (col >> 4) * 7 + (col & 15)) & 0xff) as u8
                    })
                    .collect();
                let d_sg_in = DevBuf::new(sg_send_bytes);
                let d_sg_out = DevBuf::new(sg_send_bytes * 2);
                d_sg_in.upload(&sg_in);
                barrier_c.wait();
                let comm_trait: &dyn CommBackend = &comm;
                comm_trait
                    .all_gather_strided(
                        stream.0,
                        d_sg_in.ptr,
                        d_sg_out.ptr,
                        sg_send_bytes,
                        sg_row_bytes,
                    )
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let sg_out = d_sg_out.download::<u8>(sg_send_bytes * 2);
                for row in 0..sg_rows {
                    for r in 0..2usize {
                        let dst_row_off = (row * 2 + r) * sg_row_bytes;
                        for &col in &[0usize, 15, 16, 12_799, 12_800, sg_row_bytes - 16, sg_row_bytes - 1] {
                            let exp =
                                ((r * 131 + row * 17 + (col >> 4) * 7 + (col & 15)) & 0xff) as u8;
                            assert_eq!(
                                sg_out[dst_row_off + col],
                                exp,
                                "strided AG mismatch rows={sg_rows} row={row} r={r} col={col}"
                            );
                        }
                    }
                }
                drop(d_sg_in);
                drop(d_sg_out);
            }

            // 4. Seamless transition back to 1-shot decode AR + mailbox AR + 4x CUDA graph replay!
            let mb_n = 5120usize;
            let mb_in: Vec<bf16> = (0..mb_n)
                .map(|i| bf16::from_f32(if rank == 0 { (i % 19) as f32 * 0.5 } else { -3.0 }))
                .collect();
            let d_mb_out = DevBuf::new(mb_n * 2);
            let mb_ptr = comm.next_mailbox_send_ptr().unwrap();
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_memcpy_h2d(
                        mb_ptr.0,
                        mb_in.as_ptr() as *const c_void,
                        mb_n * 2,
                    )
                },
                "post_pipe_mailbox_h2d",
            )
            .unwrap();
            barrier_c.wait();
            comm.all_reduce_from_mailbox(stream.0, d_mb_out.ptr, mb_n, DType::Bf16)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let mb_got = d_mb_out.download::<bf16>(mb_n);
            for i in 0..mb_n {
                let exp = bf16::from_f32(bf16::from_f32((i % 19) as f32 * 0.5).to_f32() - 3.0);
                assert_eq!(mb_got[i].to_bits(), exp.to_bits(), "post-pipeline mailbox mismatch at {i}");
            }

            // 4x CUDA graph replay advancing through all 4 ring slots cleanly.
            let d_g = DevBuf::new(64);
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "graph_begin",
            )
            .unwrap();
            comm.all_reduce_inplace(stream.0, d_g.ptr, 16, DType::F32).unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec) },
                "graph_end",
            )
            .unwrap();
            for rep in 1..=4 {
                let vals: Vec<f32> = (0..16).map(|i| (rep as f32) * (rank as f32 + 1.0) + i as f32).collect();
                d_g.upload(&vals);
                barrier_c.wait();
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                    "graph_launch",
                )
                .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let got = d_g.download::<f32>(16);
                for i in 0..16 {
                    assert!((got[i] - ((rep as f32) * 3.0 + 2.0 * i as f32)).abs() < 1e-5);
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "graph_destroy",
            )
            .unwrap();

            // Verify exact proxy op count: 10 (20MB) + 3 (5MB) + 2 (unaligned) + 6 (12MB AG) + 2 (odd AG) + 1 (rows=6 strided AG) + 4 (rows=256 6.55MB strided AG) + 1 (mailbox) + 4 (graph) = 33 ops!
            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= 33 {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            let st = comm.stats();
            assert_eq!(st.ops_posted, 33);
        }));
    }

    for h in handles {
        h.join().expect("RoCE 4-slot pipelined loopback rank panicked");
    }
}

#[test]
fn roce_pipelined_2flight_allreduce_chunk_sweep_parity_gpu() {
    use std::time::Instant;

    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let gid = select_roce_v2_gid(&hcas, None).unwrap();

    fn val_bf16(rank: usize, idx: usize, salt: usize) -> bf16 {
        let v = (((idx.wrapping_mul(17) + rank * 41 + salt * 13 + 5) % 127) as f32 - 63.0)
            * 0.03125;
        bf16::from_f32(v)
    }
    fn exp_bf16_bits(idx: usize, salt: usize) -> u16 {
        let r0 = val_bf16(0, idx, salt).to_f32();
        let r1 = val_bf16(1, idx, salt).to_f32();
        bf16::from_f32(r0 + r1).to_bits()
    }
    fn val_f16(rank: usize, idx: usize, salt: usize) -> f16 {
        let v = (((idx.wrapping_mul(13) + rank * 29 + salt * 7 + 3) % 97) as f32 - 48.0)
            * 0.03125;
        f16::from_f32(v)
    }
    fn exp_f16_bits(idx: usize, salt: usize) -> u16 {
        let r0 = val_f16(0, idx, salt).to_f32();
        let r1 = val_f16(1, idx, salt).to_f32();
        f16::from_f32(r0 + r1).to_bits()
    }
    fn val_f32(rank: usize, idx: usize, salt: usize) -> f32 {
        (((idx.wrapping_mul(19) + rank * 37 + salt * 11 + 1) % 109) as f32 - 54.0) * 0.0625
    }
    fn check_bf16_chunks(got: &[bf16], chunk_elems: usize, salt: usize, label: &str) {
        let n = got.len();
        let n_chunks = (n + chunk_elems - 1) / chunk_elems;
        for c in 0..n_chunks {
            let lo = c * chunk_elems;
            let hi = ((c + 1) * chunk_elems).min(n);
            let mid = lo + (hi - lo) / 2;
            for &idx in &[lo, (lo + 1).min(hi - 1), mid, hi.saturating_sub(2).max(lo), hi - 1] {
                assert_eq!(
                    got[idx].to_bits(),
                    exp_bf16_bits(idx, salt),
                    "{label}: chunk {c} boundary mismatch at idx={idx} (n={n})"
                );
            }
        }
        for idx in (0..n).step_by(997) {
            assert_eq!(
                got[idx].to_bits(),
                exp_bf16_bits(idx, salt),
                "{label}: stride mismatch at idx={idx} (n={n})"
            );
        }
    }

    // Part A: Exhaustive chunk-count sweep (`n_chunks = 1, 2, 3, 4, 8, 9, 17`), odd tails,
    // F16/F32 dtypes, back-to-back multi-kernel pipelined launches (zero inter-kernel host
    // barrier), and trailing 1-shot + CUDA Graph 4x replay epoch interop (`slot_bytes = 256 KiB`).
    {
        const SLOT_BYTES: usize = 256 * 1024;
        const SLOT_PACKS: usize = SLOT_BYTES / ffi::PACK_BYTES; // 16384
        const SLOT_BF16: usize = SLOT_BYTES / 2; // 131072
        const SLOT_F16: usize = SLOT_BYTES / 2;
        const SLOT_F32: usize = SLOT_BYTES / 4; // 65536

        let addr = free_loopback_addr();
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let addr_c = addr.clone();
            let hcas_c = hcas.clone();
            let barrier_c = Arc::clone(&barrier);
            handles.push(thread::spawn(move || -> Vec<u16> {
                let mut cfg = RoceConfig::new(2, rank, addr_c);
                cfg.hca_names = hcas_c;
                cfg.gid_index = Some(gid);
                cfg.max_bytes = SLOT_BYTES;
                cfg.max_gather_bytes = SLOT_BYTES;
                cfg.spin_limit = 20_000_000;
                let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
                cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

                let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm 2-flight Part A");
                let stream = OwnedStream::new();
                let mut expected_ops: u64 = 0;

                // A1: Direct `n_chunks == 1` edge cases (full 1-slot, partial odd-tail 1-slot,
                // and `gridDim.x == 1` tiny 1-slot) invoking `dsv4_comm_launch_pipelined_allreduce`
                // directly so the `num_chunks == 1` branch of `roce_pipelined_allreduce_kernel`
                // executes on GPU across both multi-CTA and single-CTA launches.
                let desc = comm.device_desc();
                assert_eq!(desc.slot_bytes as usize, SLOT_BYTES);
                for (ci, &(packs, blocks)) in [
                    (SLOT_PACKS, DEFAULT_MAX_BLOCKS),
                    (SLOT_PACKS - 20, DEFAULT_MAX_BLOCKS),
                    (13usize, 1u32),
                ]
                .iter()
                .enumerate()
                {
                    let d_cnt = DevBuf::new(20); // 4 x u32 stage_counters + 1 x u32 tail_counter
                    let n_elems = packs * (ffi::PACK_BYTES / 2);
                    let salt = 10 + ci;
                    let host: Vec<bf16> = (0..n_elems).map(|i| val_bf16(rank, i, salt)).collect();
                    let d_buf = DevBuf::new(n_elems * 2);
                    d_buf.upload(&host);
                    barrier_c.wait();
                    ffi::cuda_check(
                        unsafe {
                            ffi::dsv4_comm_launch_pipelined_allreduce(
                                ffi::DTYPE_BF16,
                                d_buf.ptr.0,
                                d_buf.ptr.0,
                                packs as u32,
                                desc.world_size as i32,
                                desc.rank as i32,
                                desc.hca_count as i32,
                                desc.recv_base,
                                desc.flag_base,
                                desc.send_base,
                                desc.ctrl_base,
                                desc.slot_bytes,
                                desc.epoch_addr,
                                d_cnt.ptr.0,
                                d_cnt.ptr.0 + 16,
                                desc.poison_addr,
                                desc.spin_limit as u32,
                                blocks,
                                DEFAULT_THREADS,
                                stream.0 .0,
                            )
                        },
                        "direct_pipelined_1chunk",
                    )
                    .unwrap();
                    stream.sync();
                    comm.check_health().unwrap();
                    let got = d_buf.download::<bf16>(n_elems);
                    check_bf16_chunks(&got, SLOT_BF16, salt, "A1_1chunk");
                    expected_ops += 1;
                }

                // A2: BF16 sweep over `n_chunks = 2, 3, 4, 8, 9, 17` (both exact multiples and
                // partial odd-tail final chunks of 37 x 16B packs = 296 BF16 elements).
                let chunk_cases: [usize; 6] = [2, 3, 4, 8, 9, 17];
                for (ci, &nc) in chunk_cases.iter().enumerate() {
                    for odd_tail in [false, true] {
                        let n_bytes = if odd_tail {
                            (nc - 1) * SLOT_BYTES + 37 * ffi::PACK_BYTES
                        } else {
                            nc * SLOT_BYTES
                        };
                        let n_elems = n_bytes / 2;
                        let salt = 100 + ci * 2 + usize::from(odd_tail);
                        let host: Vec<bf16> =
                            (0..n_elems).map(|i| val_bf16(rank, i, salt)).collect();
                        let d_buf = DevBuf::new(n_bytes);
                        d_buf.upload(&host);
                        barrier_c.wait();
                        comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::Bf16)
                            .unwrap();
                        stream.sync();
                        comm.check_health().unwrap();
                        let got = d_buf.download::<bf16>(n_elems);
                        check_bf16_chunks(
                            &got,
                            SLOT_BF16,
                            salt,
                            &format!("A2_bf16_nc{nc}_odd{odd_tail}"),
                        );
                        expected_ops += nc as u64;
                    }
                }

                // A3: F16 (`n_chunks = 3, 9`) and F32 (`n_chunks = 4, 17`) odd-tail bit-exact checks.
                for (ci, &nc) in [3usize, 9usize].iter().enumerate() {
                    let n_bytes = (nc - 1) * SLOT_BYTES + 23 * ffi::PACK_BYTES;
                    let n_elems = n_bytes / 2;
                    let salt = 200 + ci;
                    let host: Vec<f16> = (0..n_elems).map(|i| val_f16(rank, i, salt)).collect();
                    let d_buf = DevBuf::new(n_bytes);
                    d_buf.upload(&host);
                    barrier_c.wait();
                    comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::F16)
                        .unwrap();
                    stream.sync();
                    comm.check_health().unwrap();
                    let got = d_buf.download::<f16>(n_elems);
                    for c in 0..nc {
                        let lo = c * SLOT_F16;
                        let hi = ((c + 1) * SLOT_F16).min(n_elems);
                        for &idx in &[lo, lo + (hi - lo) / 2, hi - 1] {
                            assert_eq!(
                                got[idx].to_bits(),
                                exp_f16_bits(idx, salt),
                                "A3_f16 nc={nc} c={c} idx={idx}"
                            );
                        }
                    }
                    for idx in (0..n_elems).step_by(997) {
                        assert_eq!(got[idx].to_bits(), exp_f16_bits(idx, salt));
                    }
                    expected_ops += nc as u64;
                }
                for (ci, &nc) in [4usize, 17usize].iter().enumerate() {
                    let n_bytes = (nc - 1) * SLOT_BYTES + 19 * ffi::PACK_BYTES;
                    let n_elems = n_bytes / 4;
                    let salt = 300 + ci;
                    let host: Vec<f32> = (0..n_elems).map(|i| val_f32(rank, i, salt)).collect();
                    let d_buf = DevBuf::new(n_bytes);
                    d_buf.upload(&host);
                    barrier_c.wait();
                    comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::F32)
                        .unwrap();
                    stream.sync();
                    comm.check_health().unwrap();
                    let got = d_buf.download::<f32>(n_elems);
                    for c in 0..nc {
                        let lo = c * SLOT_F32;
                        let hi = ((c + 1) * SLOT_F32).min(n_elems);
                        for &idx in &[lo, lo + (hi - lo) / 2, hi - 1] {
                            let exp = val_f32(0, idx, salt) + val_f32(1, idx, salt);
                            assert_eq!(
                                got[idx].to_bits(),
                                exp.to_bits(),
                                "A3_f32 nc={nc} c={c} idx={idx}"
                            );
                        }
                    }
                    for idx in (0..n_elems).step_by(997) {
                        let exp = val_f32(0, idx, salt) + val_f32(1, idx, salt);
                        assert_eq!(got[idx].to_bits(), exp.to_bits());
                    }
                    expected_ops += nc as u64;
                }

                // A4: Back-to-back multi-kernel stress (`n_chunks = 2, 3, 4, 9` queued on the
                // SAME stream with ZERO inter-kernel sync or host barrier) to hammer inter-kernel
                // 4-slot reuse causality across consecutive 2-in-flight launches.
                let b2b_chunks: [usize; 4] = [2, 3, 4, 9];
                let mut b2b_bufs = Vec::with_capacity(b2b_chunks.len());
                for (bi, &nc) in b2b_chunks.iter().enumerate() {
                    let n_bytes = (nc - 1) * SLOT_BYTES + (29 + bi * 5) * ffi::PACK_BYTES;
                    let n_elems = n_bytes / 2;
                    let salt = 400 + bi;
                    let host: Vec<bf16> =
                        (0..n_elems).map(|i| val_bf16(rank, i, salt)).collect();
                    let d_buf = DevBuf::new(n_bytes);
                    d_buf.upload(&host);
                    b2b_bufs.push((d_buf, n_elems, nc, salt));
                }
                barrier_c.wait();
                for (d_buf, n_elems, nc, _) in &b2b_bufs {
                    comm.all_reduce_inplace(stream.0, d_buf.ptr, *n_elems, DType::Bf16)
                        .unwrap();
                    expected_ops += *nc as u64;
                }
                stream.sync();
                comm.check_health().unwrap();
                let mut rank_digest = Vec::new();
                for (d_buf, n_elems, nc, salt) in &b2b_bufs {
                    let got = d_buf.download::<bf16>(*n_elems);
                    check_bf16_chunks(&got, SLOT_BF16, *salt, &format!("A4_b2b_nc{nc}"));
                    for idx in (0..*n_elems).step_by(4093) {
                        rank_digest.push(got[idx].to_bits());
                    }
                }
                drop(b2b_bufs);

                // A5: Trailing 1-shot AR + 4x CUDA Graph replay verifying seamless epoch interop.
                let n_tail = 5120usize;
                let tail_host: Vec<bf16> =
                    (0..n_tail).map(|i| val_bf16(rank, i, 500)).collect();
                let d_tail = DevBuf::new(n_tail * 2);
                d_tail.upload(&tail_host);
                barrier_c.wait();
                comm.all_reduce_inplace(stream.0, d_tail.ptr, n_tail, DType::Bf16)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let tail_got = d_tail.download::<bf16>(n_tail);
                for i in 0..n_tail {
                    assert_eq!(tail_got[i].to_bits(), exp_bf16_bits(i, 500));
                }
                expected_ops += 1;

                let d_g = DevBuf::new(64);
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                    "2flight_graph_begin",
                )
                .unwrap();
                comm.all_reduce_inplace(stream.0, d_g.ptr, 16, DType::F32)
                    .unwrap();
                let mut g_exec = 0u64;
                ffi::cuda_check(
                    unsafe {
                        ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                    },
                    "2flight_graph_end",
                )
                .unwrap();
                for rep in 1..=4usize {
                    let vals: Vec<f32> = (0..16)
                        .map(|i| (rep as f32) * (rank as f32 + 1.0) + i as f32)
                        .collect();
                    d_g.upload(&vals);
                    barrier_c.wait();
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                        "2flight_graph_launch",
                    )
                    .unwrap();
                    stream.sync();
                    comm.check_health().unwrap();
                    let got = d_g.download::<f32>(16);
                    for i in 0..16 {
                        let exp = (rep as f32) * 3.0 + 2.0 * i as f32;
                        assert_eq!(got[i].to_bits(), exp.to_bits());
                    }
                    expected_ops += 1;
                }
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                    "2flight_graph_destroy",
                )
                .unwrap();

                assert_eq!(expected_ops, 145);
                barrier_c.wait();
                for _ in 0..200 {
                    if comm.stats().last_seq >= expected_ops {
                        break;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(comm.stats().ops_posted, expected_ops);
                rank_digest
            }));
        }
        let r0 = handles.remove(0).join().expect("Part A rank 0 panicked");
        let r1 = handles.remove(0).join().expect("Part A rank 1 panicked");
        assert_eq!(r0, r1, "Part A rank 0 vs rank 1 bit-exact digest diverged");
    }

    // Part B: Real 2 MiB `DEFAULT_MAX_SLOT_BYTES` prefill shapes: exact `2K` (10 chunks = 20.97 MiB),
    // exact `4K` (20 chunks = 41.94 MiB), `2K + 256` odd tail (11 chunks), trailing 1-shot AR,
    // and loopback throughput telemetry.
    {
        const SLOT_BF16: usize = DEFAULT_MAX_SLOT_BYTES / 2;
        let addr = free_loopback_addr();
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let addr_c = addr.clone();
            let hcas_c = hcas.clone();
            let barrier_c = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let mut cfg = RoceConfig::new(2, rank, addr_c);
                cfg.hca_names = hcas_c;
                cfg.gid_index = Some(gid);
                cfg.max_bytes = DEFAULT_MAX_SLOT_BYTES;
                cfg.max_gather_bytes = DEFAULT_MAX_SLOT_BYTES;
                cfg.spin_limit = 20_000_000;
                let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
                cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

                let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm 2-flight Part B");
                let stream = OwnedStream::new();
                let mut expected_ops: u64 = 0;

                for (ci, &(n_elems, expected_chunks, label)) in [
                    (2048usize * 5120, 10u64, "2K_10chunks"),
                    (4096usize * 5120, 20u64, "4K_20chunks"),
                    (2048usize * 5120 + 256, 11u64, "2K_odd11chunks"),
                ]
                .iter()
                .enumerate()
                {
                    let salt = 600 + ci;
                    let host: Vec<bf16> =
                        (0..n_elems).map(|i| val_bf16(rank, i, salt)).collect();
                    let d_buf = DevBuf::new(n_elems * 2);
                    d_buf.upload(&host);
                    barrier_c.wait();
                    comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::Bf16)
                        .unwrap();
                    stream.sync();
                    comm.check_health().unwrap();
                    let got = d_buf.download::<bf16>(n_elems);
                    check_bf16_chunks(&got, SLOT_BF16, salt, label);
                    expected_ops += expected_chunks;

                    // Warmup + 5-iter back-to-back loopback timing on exact 2K and 4K shapes.
                    if expected_chunks == 10 || expected_chunks == 20 {
                        barrier_c.wait();
                        comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::Bf16)
                            .unwrap();
                        stream.sync();
                        expected_ops += expected_chunks;

                        const ITERS: usize = 5;
                        barrier_c.wait();
                        let t0 = Instant::now();
                        for _ in 0..ITERS {
                            comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::Bf16)
                                .unwrap();
                        }
                        stream.sync();
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3 / ITERS as f64;
                        comm.check_health().unwrap();
                        expected_ops += expected_chunks * ITERS as u64;
                        if rank == 0 {
                            let payload_gb = (n_elems * 2) as f64 / 1e9;
                            eprintln!(
                                "2-flight loopback {label}: {:.3} ms/AR ({:.2} GB/s unidirectional payload)",
                                elapsed_ms,
                                payload_gb / (elapsed_ms * 1e-3),
                            );
                        }
                    }
                }

                // Trailing 1-shot decode AR epoch interop after 4K pipelined bursts.
                let n_tail = 5120usize;
                let tail_host: Vec<bf16> =
                    (0..n_tail).map(|i| val_bf16(rank, i, 700)).collect();
                let d_tail = DevBuf::new(n_tail * 2);
                d_tail.upload(&tail_host);
                barrier_c.wait();
                comm.all_reduce_inplace(stream.0, d_tail.ptr, n_tail, DType::Bf16)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let tail_got = d_tail.download::<bf16>(n_tail);
                for i in 0..n_tail {
                    assert_eq!(tail_got[i].to_bits(), exp_bf16_bits(i, 700));
                }
                expected_ops += 1;

                assert_eq!(expected_ops, 222);
                barrier_c.wait();
                for _ in 0..200 {
                    if comm.stats().last_seq >= expected_ops {
                        break;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(comm.stats().ops_posted, expected_ops);
            }));
        }
        for h in handles {
            h.join().expect("Part B rank panicked");
        }
    }
}

#[test]
fn roce_selective_cqe_soak_and_park_gpu() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let addr = free_loopback_addr();
    let barrier = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = 64 * 1024;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm selective CQE init");
            let stream = OwnedStream::new();
            let n_hcas = comm.hca_names().len() as u64;

            // 1. 512-op CUDA Graph soak (> 2x DSV4_ROCE_SEND_DEPTH=256, 32 signaled batches of 16)
            //    verifying selective CQE signaling never overflows SQ or stalls CQ.
            let n_elems = 128usize; // 256 B BF16 (exercises raised max_inline_data <= 256 B)
            let d_buf = DevBuf::new(n_elems * 2);
            let anti: Vec<bf16> = (0..n_elems)
                .map(|i| {
                    let v = ((i % 17) as f32 + 1.0) * 0.125;
                    bf16::from_f32(if rank == 0 { v } else { -v })
                })
                .collect();
            d_buf.upload(&anti);

            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "cqe_soak_begin",
            )
            .unwrap();
            for _ in 0..16 {
                comm.all_reduce_inplace(stream.0, d_buf.ptr, n_elems, DType::Bf16)
                    .unwrap();
            }
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                },
                "cqe_soak_end",
            )
            .unwrap();

            // Launch 32 replays in 8 synced batches of 4 graphs (64 ops/batch, 512 total) so
            // single-GPU 2-rank loopback never starves hardware graph queues across 2 streams.
            for _ in 0..8 {
                barrier_c.wait();
                for _ in 0..4 {
                    ffi::cuda_check(
                        unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                        "cqe_soak_launch",
                    )
                    .unwrap();
                }
                stream.sync();
                comm.check_health().unwrap();
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "cqe_soak_destroy",
            )
            .unwrap();

            let out_zero = d_buf.download::<bf16>(n_elems);
            for (i, v) in out_zero.iter().enumerate() {
                assert_eq!(v.to_bits(), 0, "rank {rank} soak anti-sum non-zero at {i}");
            }

            // 2. Post 7 unsignaled ops (mid-batch: 512 + 7 = 519), then quiescent park & wake!
            //    `drain_all_outstanding` MUST NOT hang on the 7 trailing unsignaled ops.
            let d_f32 = DevBuf::new(64);
            for step in 0..7usize {
                let vals: Vec<f32> = (0..16)
                    .map(|i| (rank as f32 + 1.0) * ((step + i + 1) as f32))
                    .collect();
                d_f32.upload(&vals);
                barrier_c.wait();
                comm.all_reduce_inplace(stream.0, d_f32.ptr, 16, DType::F32)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let got = d_f32.download::<f32>(16);
                for i in 0..16 {
                    assert_eq!(got[i].to_bits(), (3.0 * (step + i + 1) as f32).to_bits());
                }
            }

            comm.enter_quiescent_park(stream.0).unwrap();
            for _ in 0..500 {
                if comm.is_parked() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert!(comm.is_parked(), "rank {rank} proxy failed to park mid-batch");
            comm.wake_from_park();

            // 3. Post 9 more ops after wake (519 + 9 = 528 = exact 33rd signaled batch of 16)
            //    verifying batch_ops accounting completes cleanly across park/wake!
            for step in 7..16usize {
                let vals: Vec<f32> = (0..16)
                    .map(|i| (rank as f32 + 1.0) * ((step + i + 1) as f32))
                    .collect();
                d_f32.upload(&vals);
                barrier_c.wait();
                comm.all_reduce_inplace(stream.0, d_f32.ptr, 16, DType::F32)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();
                let got = d_f32.download::<f32>(16);
                for i in 0..16 {
                    assert_eq!(got[i].to_bits(), (3.0 * (step + i + 1) as f32).to_bits());
                }
            }

            barrier_c.wait();
            for _ in 0..200 {
                let st = comm.stats();
                if st.last_seq >= 528 && st.writes_completed >= 528 * n_hcas {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            let st = comm.stats();
            assert_eq!(st.ops_posted, 528);
            assert_eq!(st.writes_completed, 528 * n_hcas);
        }));
    }

    for h in handles {
        h.join().expect("RoCE selective CQE soak rank panicked");
    }
}

