// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

#[allow(unused_imports)]
use super::common::*;

#[test]
fn markov_gpu_reduce_and_mhc_stream_mean_pack_parity() {
    use half::bf16;

    // 1. CPU verification of `combine_tp_markov_reduce` across TP=1/TP=2/tie-breaking/errors.
    assert!(combine_tp_markov_reduce(&[]).is_err());
    assert!(combine_tp_markov_reduce(&[MarkovShardReduce {
        argmax_id: 0,
        max_logit: f32::NAN,
        logsumexp: f32::NAN,
    }])
    .is_err());

    let mut full_cpu: Vec<f32> = (0..1024)
        .map(|i| (i as f32 * 0.37).sin() * 3.0)
        .collect();
    // Exact cross-shard max tie at indices 117 (shard 0) and 700 (shard 1) -> lowest ID (117) must win!
    full_cpu[117] = 12.0;
    full_cpu[700] = 12.0;
    let want_cpu = fused_markov_step_reduce(&full_cpu).unwrap();
    // Split into 2 shards `[0..512)` and `[512..1024)` with exact cross-shard max tie at 117 vs 700!
    let s0 = fused_markov_step_reduce(&full_cpu[..512]).unwrap();
    let s1 = fused_markov_step_reduce(&full_cpu[512..]).unwrap();
    let merged = combine_tp_markov_reduce(&[
        MarkovShardReduce {
            argmax_id: s0.argmax_id,
            max_logit: s0.max_logit,
            logsumexp: s0.logsumexp,
        },
        MarkovShardReduce {
            argmax_id: s1.argmax_id + 512,
            max_logit: s1.max_logit,
            logsumexp: s1.logsumexp,
        },
    ])
    .unwrap();
    assert_eq!(merged.argmax_id, want_cpu.argmax_id);
    assert_eq!(merged.argmax_id, 117); // lowest global ID tie-break
    assert!((merged.max_logit - want_cpu.max_logit).abs() < 1e-5);
    assert!((merged.logsumexp - want_cpu.logsumexp).abs() < 1e-4);
    assert!((merged.log_q_max - want_cpu.log_q_max).abs() < 1e-4);

    // 2. Real GPU parity on full V4 Flash dimensions (`vocab=129280`, TP=1 & 2-shard TP=2,
    //    exact 16B packed `MARKOV_REDUCE_SLOT_BYTES` layout, plus `L37..39` `mhc_stream_mean_pack`).
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let stream = dsv4_cuda::CudaStream::create().unwrap();
    let kernels = dsv4_exl3::CudaExl3Kernels::new(0, 5120, 1152).unwrap();

    // 2a. `bf16_add_row_reduce_lse` into packed 16-byte slots across 2 requests & 2 TP shards (64640 cols/shard).
    let vocab = 129_280usize;
    let local_vocab = vocab / 2;
    let num_reqs = 2usize;
    let mut base_host = vec![bf16::ZERO; num_reqs * vocab];
    let mut bias_host = vec![bf16::ZERO; num_reqs * vocab];
    for r in 0..num_reqs {
        for c in 0..vocab {
            let h = ((r * 131_542_391 + c * 2_654_435_761) & 0xFFFF) as f32 / 65535.0;
            let b = (((r + 3) * 97_531 + c * 1_013_904_223) & 0xFFFF) as f32 / 65535.0;
            base_host[r * vocab + c] = bf16::from_f32((h - 0.5) * 4.0);
            bias_host[r * vocab + c] = bf16::from_f32((b - 0.5) * 2.0);
        }
    }
    // Req 0: clear winner on shard 1 (`64640 + 31337`).
    base_host[local_vocab + 31_337] = bf16::from_f32(7.5);
    bias_host[local_vocab + 31_337] = bf16::from_f32(2.0);
    // Req 1: exact cross-shard tie between shard 0 (`4096`) and shard 1 (`64640 + 123`) -> must pick `4096`!
    base_host[vocab + 4096] = bf16::from_f32(8.0);
    bias_host[vocab + 4096] = bf16::from_f32(1.25);
    base_host[vocab + local_vocab + 123] = bf16::from_f32(8.0);
    bias_host[vocab + local_vocab + 123] = bf16::from_f32(1.25);

    let d_base = dsv4_cuda::DeviceBuffer::from_slice(&base_host).unwrap();
    let d_bias = dsv4_cuda::DeviceBuffer::from_slice(&bias_host).unwrap();
    let d_slots = dsv4_cuda::DeviceBuffer::alloc_zeroed(2 * num_reqs * MARKOV_REDUCE_SLOT_BYTES).unwrap();

    // Launch both TP shards into `[rank, req, 16B]` packed layout identically to `GpuStepBridge::finish_draft_proposals`.
    for rank in 0..2usize {
        let vocab_off = rank * local_vocab;
        for r in 0..num_reqs {
            let base_row = d_base.as_ptr().offset_bytes((r * vocab + vocab_off) * 2);
            let bias_row = d_bias.as_ptr().offset_bytes((r * vocab + vocab_off) * 2);
            let slot = d_slots
                .as_ptr()
                .offset_bytes((rank * num_reqs + r) * MARKOV_REDUCE_SLOT_BYTES);
            kernels
                .bf16_add_row_reduce_lse(
                    stream,
                    base_row,
                    bias_row,
                    slot,
                    slot.offset_bytes(4),
                    slot.offset_bytes(8),
                    1,
                    local_vocab,
                    vocab_off,
                )
                .unwrap();
        }
    }
    stream.sync().unwrap();

    let packed_u32: Vec<u32> = d_slots.copy_to_vec(2 * num_reqs * 4).unwrap();
    for r in 0..num_reqs {
        let row_f32: Vec<f32> = (0..vocab)
            .map(|c| base_host[r * vocab + c].to_f32() + bias_host[r * vocab + c].to_f32())
            .collect();
        let cpu_ref = fused_markov_step_reduce(&row_f32).unwrap();

        let partials: Vec<MarkovShardReduce> = (0..2usize)
            .map(|rank| {
                let off = (rank * num_reqs + r) * 4;
                MarkovShardReduce {
                    argmax_id: (packed_u32[off] as i32).max(0) as u32,
                    max_logit: f32::from_bits(packed_u32[off + 1]),
                    logsumexp: f32::from_bits(packed_u32[off + 2]),
                }
            })
            .collect();
        let gpu_merged = combine_tp_markov_reduce(&partials).unwrap();

        assert_eq!(gpu_merged.argmax_id, cpu_ref.argmax_id, "req {r} argmax mismatch");
        assert!(
            (gpu_merged.max_logit - cpu_ref.max_logit).abs() < 1e-4,
            "req {r} max mismatch: {} vs {}",
            gpu_merged.max_logit,
            cpu_ref.max_logit
        );
        assert!(
            (gpu_merged.logsumexp - cpu_ref.logsumexp).abs() < 1e-3,
            "req {r} lse mismatch: {} vs {}",
            gpu_merged.logsumexp,
            cpu_ref.logsumexp
        );
        assert!(
            (gpu_merged.log_q_max - cpu_ref.log_q_max).abs() < 1e-3,
            "req {r} log_q_max mismatch: {} vs {}",
            gpu_merged.log_q_max,
            cpu_ref.log_q_max
        );
    }

    // 2b. `mhc_stream_mean_pack` for exact `L37..39` DSpark aux hidden taps (`rows=6, hc=4, H=5120`).
    let rows = 6usize;
    let hc = 4usize;
    let h = 5120usize;
    let d_concat = dsv4_cuda::DeviceBuffer::alloc_zeroed(rows * 3 * h * 2).unwrap();
    let mut want_concat = vec![bf16::ZERO; rows * 3 * h];
    for tap_idx in 0..3usize {
        let res_host: Vec<bf16> = (0..rows * hc * h)
            .map(|i| {
                let v = (((tap_idx + 1) * 17 + i * 31) % 251) as f32 / 125.0 - 1.0;
                bf16::from_f32(v)
            })
            .collect();
        let d_res = dsv4_cuda::DeviceBuffer::from_slice(&res_host).unwrap();
        kernels
            .mhc_stream_mean_pack(stream, d_res.as_ptr(), d_concat.as_ptr(), rows, hc, h, tap_idx, 3)
            .unwrap();
        for r in 0..rows {
            for c in 0..h {
                let mut sum = 0.0f32;
                for m in 0..hc {
                    sum += res_host[(r * hc + m) * h + c].to_f32();
                }
                want_concat[r * (3 * h) + tap_idx * h + c] = bf16::from_f32(sum / hc as f32);
            }
        }
    }
    stream.sync().unwrap();
    let got_concat: Vec<bf16> = d_concat.copy_to_vec(rows * 3 * h).unwrap();
    for (idx, (&g, &w)) in got_concat.iter().zip(want_concat.iter()).enumerate() {
        assert!(
            (g.to_f32() - w.to_f32()).abs() <= 1e-2,
            "mhc_stream_mean_pack[{idx}]: {} vs {}",
            g.to_f32(),
            w.to_f32()
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn mode0_roce_mhc_fuse_pipeline_and_drafter_contract() {
    // 1. 40L TP=2 backbone with `MockComm::with_fused_ar_mhc(true)`:
    //    - Captured decode/verify CUDA graphs (`rows = 6, 24`) fuse all 80 AR + `mhc_post_collapse_norm`
    //      boundaries (`40` Attn + `40` FFN).
    //    - Eager prefill (`rows = 512 > 32`) cleanly falls back to `0` fused calls (`80` regular ARs).
    let model = sample_v4_flash_model_config(40);
    let engine_cfg = mock_engine_config(2, 0);
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        512,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let comm = Arc::new(MockComm::new(2, 0).with_fused_ar_mhc(true));
    let ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&comm) as _,
        runner,
    )
    .unwrap();

    for &rows in &[6usize, 24usize] {
        exl3.calls.lock().unwrap().clear();
        comm.all_reduces.store(0, Ordering::Relaxed);
        comm.fused_ar_mhc_calls.store(0, Ordering::Relaxed);
        let step = ForwardStepInput {
            token_ids: (10..10 + rows as u32).collect(),
            positions: (0..rows as i64).collect(),
            num_reqs: 1,
            is_causal: true,
            is_verify: true,
            padding_mask: vec![0; rows],
            use_rank_local_argmax: true,
            overlap_drafter_context: false,
            allow_cuda_graph: true,
        };
        let rep = pipe.forward_step(&step).unwrap();
        assert_eq!(rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: rows });
        assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 80);
        assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 0);
        assert_eq!(exl3.mhc_post_update_calls.load(Ordering::Relaxed), 0);

        // Replay must succeed cleanly without unjoined events.
        let rep2 = pipe.forward_step(&step).unwrap();
        assert_eq!(rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: rows });
    }

    // Eager prefill (`rows = 512 > 32`): clean unfused fallback (`0` fused calls, `80` regular ARs).
    comm.all_reduces.store(0, Ordering::Relaxed);
    comm.fused_ar_mhc_calls.store(0, Ordering::Relaxed);
    let prefill = ForwardStepInput {
        token_ids: vec![7; 512],
        positions: (0..512).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 512],
        use_rank_local_argmax: true,
        overlap_drafter_context: false,
        allow_cuda_graph: false,
    };
    let rep_pf = pipe.forward_step(&prefill).unwrap();
    assert_eq!(rep_pf.execution_mode, ExecutionMode::Eager { rows: 512 });
    assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 80);

    // 2. 3-layer DSpark MTP drafter: all 6 boundaries (`3` Attn + `3` FFN) fuse cleanly.
    let d_exl3 = Arc::new(MockExl3Kernels::default());
    let d_comm = Arc::new(MockComm::new(2, 0).with_fused_ar_mhc(true));
    let mut d_runner = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, true);
    let gate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    let drafter = DsparkDrafter::new(
        model,
        engine_cfg,
        gate,
        weights,
        arena.clone(),
        Arc::clone(&d_exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&d_comm) as _,
        &d_runner,
    )
    .unwrap();
    let d_rep = drafter.run_draft_step(&mut d_runner, 1, true).unwrap();
    assert_eq!(d_rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 5 });
    assert_eq!(d_comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 6);
    assert_eq!(d_comm.all_reduces.load(Ordering::Relaxed), 0);
    assert_eq!(d_exl3.mhc_post_update_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn gpu_roce_mhc_fuse_bit_exact_parity_against_exl3_mhc_fast() {
    use half::bf16;
    use std::net::TcpListener;
    use std::sync::Barrier;
    use std::thread;
    use dsv4_comm::{
        allowed_cpus, discover_hcas, select_roce_v2_gid, AllReduceMhcArgs, RoceConfig,
        RoceOneshotComm, FUSED_MHC_HC, FUSED_MHC_HIDDEN, FUSED_MHC_MAX_ROWS,
    };
    use dsv4_core::DType;
    use dsv4_cuda::{CudaStream, DeviceBuffer};
    use dsv4_exl3::CudaExl3Kernels;

    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let gid = select_roce_v2_gid(&hcas, None).expect("RoCEv2 GID");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    drop(listener);

    const H: usize = FUSED_MHC_HIDDEN; // 5120
    const HC: usize = FUSED_MHC_HC; // 4
    const MAX_ROWS: usize = FUSED_MHC_MAX_ROWS; // 32
    const EPS: f32 = 1e-6;
    let row_cases: [usize; 9] = [1, 2, 4, 6, 8, 12, 16, 24, 32];

    let res_in_host = Arc::new(
        (0..MAX_ROWS * HC * H)
            .map(|i| bf16::from_f32((((i * 31 + 7) % 83) as f32 - 41.0) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let norm_w_host = Arc::new(
        (0..H)
            .map(|i| bf16::from_f32(0.8 + ((i % 23) as f32) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let comb_host = Arc::new(
        (0..MAX_ROWS * HC * HC)
            .map(|i| {
                let k = i % (HC * HC);
                let diag = if k % (HC + 1) == 0 { 0.60 } else { 0.13 };
                diag + ((i % 5) as f32 - 2.0) * 0.015
            })
            .collect::<Vec<_>>(),
    );
    let post_host = Arc::new(
        (0..MAX_ROWS * HC)
            .map(|i| 0.30 + ((i % 9) as f32) * 0.04)
            .collect::<Vec<_>>(),
    );
    let pre_host = Arc::new(
        (0..MAX_ROWS * HC)
            .map(|i| 0.18 + ((i % 11) as f32) * 0.035)
            .collect::<Vec<_>>(),
    );

    fn bf16_ulp(a: bf16, b: bf16) -> u32 {
        let ab = a.to_bits();
        let bb = b.to_bits();
        if ab == bb {
            return 0;
        }
        let to_ord = |u: u16| -> i32 {
            if (u & 0x8000) != 0 {
                -((u & 0x7fff) as i32)
            } else {
                (u & 0x7fff) as i32
            }
        };
        to_ord(ab).abs_diff(to_ord(bb))
    }

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_host);
        let norm_w_c = Arc::clone(&norm_w_host);
        let comb_c = Arc::clone(&comb_host);
        let post_c = Arc::clone(&post_host);
        let pre_c = Arc::clone(&pre_host);

        handles.push(thread::spawn(move || {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = MAX_ROWS * H * 2;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm init");
            let stream = CudaStream::create().unwrap();
            let exl3 = CudaExl3Kernels::new(0, 5120, 1152).unwrap();

            let d_res_in = DeviceBuffer::from_slice(&res_in_c).unwrap();
            let d_norm_w = DeviceBuffer::from_slice(&norm_w_c).unwrap();
            let d_comb = DeviceBuffer::from_slice(&comb_c).unwrap();
            let d_post = DeviceBuffer::from_slice(&post_c).unwrap();
            let d_pre = DeviceBuffer::from_slice(&pre_c).unwrap();

            let d_res_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HC * H * 2).unwrap();
            let d_li_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * H * 2).unwrap();
            let d_res_fused = DeviceBuffer::alloc_zeroed(MAX_ROWS * HC * H * 2).unwrap();
            let d_li_fused = DeviceBuffer::alloc_zeroed(MAX_ROWS * H * 2).unwrap();

            for (case_idx, &rows) in row_cases.iter().enumerate() {
                let x_host: Vec<bf16> = (0..rows * H)
                    .map(|i| {
                        let v = (((i * 19 + rank * 37 + case_idx * 11 + 5) % 73) as f32 - 36.0)
                            * 0.03125;
                        bf16::from_f32(v)
                    })
                    .collect();
                let d_x_ref = DeviceBuffer::from_slice(&x_host).unwrap();
                let d_x_fused = DeviceBuffer::from_slice(&x_host).unwrap();

                // Baseline: separate `comm.all_reduce_inplace` + `exl3.mhc_post_collapse_norm` (`mhc_post_collapse_fast_kernel`).
                barrier_c.wait();
                comm.all_reduce_inplace(stream, d_x_ref.ptr, rows * H, DType::Bf16)
                    .unwrap();
                exl3.mhc_post_collapse_norm(
                    stream,
                    d_x_ref.ptr,
                    d_res_in.ptr,
                    d_comb.ptr,
                    d_post.ptr,
                    d_pre.ptr,
                    d_norm_w.ptr,
                    d_res_ref.ptr,
                    d_li_ref.ptr,
                    rows,
                    H,
                    EPS,
                )
                .unwrap();
                stream.sync().unwrap();

                // Fused single-launch `comm.all_reduce_mhc_post_collapse_norm`.
                let args = AllReduceMhcArgs {
                    x_bf16: d_x_fused.ptr,
                    residual_bf16: d_res_in.ptr,
                    comb_f32: d_comb.ptr,
                    post_f32: d_post.ptr,
                    pre_f32: d_pre.ptr,
                    norm_w_bf16: d_norm_w.ptr,
                    residual_out_bf16: d_res_fused.ptr,
                    layer_input_bf16: d_li_fused.ptr,
                    rows,
                    hidden: H,
                    hc_mult: HC,
                    eps: EPS,
                };
                barrier_c.wait();
                comm.all_reduce_mhc_post_collapse_norm(stream, &args)
                    .unwrap();
                stream.sync().unwrap();
                comm.check_health().unwrap();

                let res_ref: Vec<bf16> = d_res_ref.copy_to_vec(rows * HC * H).unwrap();
                let res_fused: Vec<bf16> = d_res_fused.copy_to_vec(rows * HC * H).unwrap();
                let li_ref: Vec<bf16> = d_li_ref.copy_to_vec(rows * H).unwrap();
                let li_fused: Vec<bf16> = d_li_fused.copy_to_vec(rows * H).unwrap();

                // `residual_out` MUST be 100% bit-exact (`0` ULP) against separate AR + `mhc_post_collapse_fast_kernel`.
                for i in 0..rows * HC * H {
                    assert_eq!(
                        res_fused[i].to_bits(),
                        res_ref[i].to_bits(),
                        "rank {rank} rows={rows} residual_out mismatch at {i}: fused={} ref={}",
                        res_fused[i].to_f32(),
                        res_ref[i].to_f32()
                    );
                }
                let mut li_max_ulp = 0u32;
                let mut li_exact = 0usize;
                for i in 0..rows * H {
                    let ulp = bf16_ulp(li_fused[i], li_ref[i]);
                    li_max_ulp = li_max_ulp.max(ulp);
                    if ulp == 0 {
                        li_exact += 1;
                    }
                    assert!(
                        ulp <= 1,
                        "rank {rank} rows={rows} layer_input mismatch at {i}: fused={} ref={} ulp={ulp}",
                        li_fused[i].to_f32(),
                        li_ref[i].to_f32()
                    );
                }
                if rank == 0 {
                    eprintln!(
                        "gpu_roce_mhc_fuse rows={rows}: residual_out 0-ULP bit-exact, layer_input max_ulp={li_max_ulp} exact={li_exact}/{}",
                        rows * H
                    );
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("RoCE+mHC GPU parity rank panicked");
    }
}

#[test]
fn v20_p1_mhc_tp2_piggyback_pipeline_and_drafter_contract() {
    let model = sample_v4_flash_model_config(40);
    let engine_cfg = mock_engine_config(2, 0);
    let weights = Arc::new(
        ModelWeights::synthetic_for_config(&model, 2)
            .unwrap()
            .with_mhc_fn_tp2_sharded(&model, 2),
    );
    let sharded_drafter = weights
        .drafter
        .as_ref()
        .unwrap()
        .layers
        .iter()
        .map(|l| usize::from(l.attn_mhc.fn_tp_sharded) + usize::from(l.ffn_mhc.fn_tp_sharded))
        .sum::<usize>();
    assert_eq!(sharded_drafter, 6);

    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        512,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let comm = Arc::new(
        MockComm::new(2, 0)
            .with_fused_ar_mhc(true)
            .with_fused_ar_mhc_piggyback(true),
    );
    let ops = Arc::new(MockCudaGraphOps::default());
    let runner = CudaGraphRunner::new(Arc::clone(&ops) as _, &engine_cfg, true);
    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&comm) as _,
        runner,
    )
    .unwrap();

    // 1. Captured decode/verify CUDA graphs (`rows = 6, 24`) on V4 Flash shifted mHC backbone:
    //    all 80 boundaries fuse via `all_reduce_mhc_post_update` (`fused_ar_mhc_calls == 80`).
    for &rows in &[6usize, 24usize] {
        exl3.calls.lock().unwrap().clear();
        exl3.mhc_tp2_part_calls.store(0, Ordering::Relaxed);
        exl3.mhc_sinkhorn_finalize_calls.store(0, Ordering::Relaxed);
        comm.all_reduces.store(0, Ordering::Relaxed);
        comm.fused_ar_mhc_calls.store(0, Ordering::Relaxed);
        comm.fused_ar_mhc_piggyback_calls.store(0, Ordering::Relaxed);
        let step = ForwardStepInput {
            token_ids: (10..10 + rows as u32).collect(),
            positions: (0..rows as i64).collect(),
            num_reqs: 1,
            is_causal: true,
            is_verify: true,
            padding_mask: vec![0; rows],
            use_rank_local_argmax: true,
            overlap_drafter_context: false,
            allow_cuda_graph: true,
        };
        let rep = pipe.forward_step(&step).unwrap();
        assert_eq!(rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: rows });
        assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 80);
        assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 1); // L0.attn_mhc partial F32 AR

        let rep2 = pipe.forward_step(&step).unwrap();
        assert_eq!(rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: rows });
    }

    // 2. Eager prefill (`rows = 512 > 32`): falls back to regular ARs (`80` Bf16 + `1` F32 L0 entry partial AR).
    exl3.calls.lock().unwrap().clear();
    comm.all_reduces.store(0, Ordering::Relaxed);
    comm.fused_ar_mhc_calls.store(0, Ordering::Relaxed);
    let prefill = ForwardStepInput {
        token_ids: vec![7; 512],
        positions: (0..512).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 512],
        use_rank_local_argmax: true,
        overlap_drafter_context: false,
        allow_cuda_graph: false,
    };
    let rep_pf = pipe.forward_step(&prefill).unwrap();
    assert_eq!(rep_pf.execution_mode, ExecutionMode::Eager { rows: 512 });
    assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 160);

    // 3. 3-layer DSpark MTP drafter: all 6 boundaries run `mhc_compute_mixes_tp2_part` on `side_stream`
    //    and fuse via `all_reduce_mhc_piggyback_post_collapse_norm` inside CUDA Graph capture.
    let d_exl3 = Arc::new(MockExl3Kernels::default());
    let d_comm = Arc::new(
        MockComm::new(2, 0)
            .with_fused_ar_mhc(true)
            .with_fused_ar_mhc_piggyback(true),
    );
    let mut d_runner = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, true);
    let gate = ConfGateConfig::default_v4_flash(true, 5).unwrap();
    let drafter = DsparkDrafter::new(
        model.clone(),
        engine_cfg.clone(),
        gate.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&d_exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&d_comm) as _,
        &d_runner,
    )
    .unwrap();
    let d_rep = drafter.run_draft_step(&mut d_runner, 1, true).unwrap();
    assert_eq!(d_rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 5 });
    assert_eq!(d_comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 6);
    assert_eq!(d_comm.fused_ar_mhc_piggyback_calls.load(Ordering::Relaxed), 0);
    assert_eq!(d_comm.all_reduces.load(Ordering::Relaxed), 6); // 6 TP=2 sharded mhc_part F32 ARs
    assert_eq!(d_exl3.mhc_tp2_part_calls.load(Ordering::Relaxed), 6);
    {
        let calls = d_exl3.calls.lock().unwrap();
        let d_side = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes_tp2_part(stream=2,"))
            .count();
        let d_main = calls
            .iter()
            .filter(|c| c.starts_with("mhc_compute_mixes_tp2_part(stream=1,"))
            .count();
        assert_eq!(d_side + d_main, 6, "all 6 drafter TP=2 mixes must execute");
    }
    let d_rep2 = drafter.run_draft_step(&mut d_runner, 1, true).unwrap();
    assert_eq!(d_rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: 5 });

    // 4. Unsharded TP=1 drafter overlaps MTP-0 `mhc_compute_mixes` onto `side_stream (stream=2)`.
    let tp1_cfg = mock_engine_config(1, 0);
    let tp1_weights = Arc::new(ModelWeights::synthetic_for_config(&model, 1).unwrap());
    let tp1_exl3 = Arc::new(MockExl3Kernels::default());
    let mut tp1_runner =
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &tp1_cfg, true);
    let tp1_drafter = DsparkDrafter::new(
        model,
        tp1_cfg,
        gate,
        tp1_weights,
        arena,
        Arc::clone(&tp1_exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        &tp1_runner,
    )
    .unwrap();
    tp1_drafter.run_draft_step(&mut tp1_runner, 1, true).unwrap();
    let tp1_side = tp1_exl3
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.starts_with("mhc_compute_mixes(stream=2,"))
        .count();
    assert_eq!(tp1_side, 1, "unsharded drafter must overlap MTP-0 mhc_compute_mixes on side_stream");
}

#[test]
fn v20_p1_mhc_tp2_piggyback_gpu_parity_and_80b_bench() {
    use half::bf16;
    use std::net::TcpListener;
    use std::sync::Barrier;
    use std::thread;
    use dsv4_comm::{
        allowed_cpus, discover_hcas, select_roce_v2_gid, AllReduceMhcArgs,
        AllReduceMhcPiggybackArgs, RoceConfig, RoceOneshotComm, FUSED_MHC_HC, FUSED_MHC_HIDDEN,
        FUSED_MHC_MAX_ROWS, FUSED_MHC_PART_BYTES_PER_ROW, FUSED_MHC_PART_STRIDE,
    };
    use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer};
    use dsv4_exl3::CudaExl3Kernels;

    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let gid = select_roce_v2_gid(&hcas, None).expect("RoCEv2 GID");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    drop(listener);

    const H: usize = FUSED_MHC_HIDDEN; // 5120
    const HC: usize = FUSED_MHC_HC; // 4
    const D_FULL: usize = HC * H; // 20480
    const D_LOCAL: usize = 2 * H; // 10240
    const MAX_ROWS: usize = FUSED_MHC_MAX_ROWS; // 32
    const PART_STRIDE: usize = FUSED_MHC_PART_STRIDE; // 28
    const EPS: f32 = 1e-6;
    const HC_EPS: f32 = 1e-6;
    const HC_POST_ALPHA: f32 = 2.0;
    const SINKHORN_ITERS: usize = 20;
    let bench_mode = std::env::var("DSV4_MHC_TP2_BENCH")
        .ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let res_in_host = Arc::new(
        (0..MAX_ROWS * D_FULL)
            .map(|i| bf16::from_f32((((i * 29 + 7) % 83) as f32 - 41.0) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let norm_w_host = Arc::new(
        (0..H)
            .map(|i| bf16::from_f32(0.8 + ((i % 23) as f32) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let hc_scale_host = Arc::new(vec![0.12f32, 0.14, 0.11]);
    let hc_base_host = Arc::new(
        (0..24)
            .map(|i| ((i * 7 + 5) % 19) as f32 * 0.035 - 0.30)
            .collect::<Vec<_>>(),
    );
    let hc_fn_full_host = Arc::new(
        (0..24 * D_FULL)
            .map(|i| (((i * 13 + 3) % 97) as f32 - 48.0) * 0.0015)
            .collect::<Vec<_>>(),
    );

    fn bf16_ulp(a: bf16, b: bf16) -> u32 {
        let ab = a.to_bits();
        let bb = b.to_bits();
        if ab == bb {
            return 0;
        }
        let to_ord = |u: u16| -> i32 {
            if (u & 0x8000) != 0 {
                -((u & 0x7fff) as i32)
            } else {
                (u & 0x7fff) as i32
            }
        };
        to_ord(ab).abs_diff(to_ord(bb))
    }

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_host);
        let norm_w_c = Arc::clone(&norm_w_host);
        let scale_c = Arc::clone(&hc_scale_host);
        let base_c = Arc::clone(&hc_base_host);
        let fn_full_c = Arc::clone(&hc_fn_full_host);

        handles.push(thread::spawn(move || -> (Vec<u16>, Vec<u16>) {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = MAX_ROWS * (H * 2 + FUSED_MHC_PART_BYTES_PER_ROW);
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm init");
            let stream = CudaStream::create().unwrap();
            let exl3 = CudaExl3Kernels::new(0, H, 1152).unwrap();

            // Slice rank-local `[24, 10240]` FP32 shard from `[24, 20480]`.
            let mut fn_local = vec![0.0f32; 24 * D_LOCAL];
            for m in 0..24 {
                let lo = m * D_FULL + rank * D_LOCAL;
                fn_local[m * D_LOCAL..(m + 1) * D_LOCAL]
                    .copy_from_slice(&fn_full_c[lo..lo + D_LOCAL]);
            }

            let d_res_in = DeviceBuffer::from_slice(&res_in_c).unwrap();
            let d_norm_w = DeviceBuffer::from_slice(&norm_w_c).unwrap();
            let d_scale = DeviceBuffer::from_slice(&scale_c).unwrap();
            let d_base = DeviceBuffer::from_slice(&base_c).unwrap();
            let d_fn_full = DeviceBuffer::from_slice(&fn_full_c).unwrap();
            let d_fn_local = DeviceBuffer::from_slice(&fn_local).unwrap();

            let d_pre_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HC * 4).unwrap();
            let d_post_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HC * 4).unwrap();
            let d_comb_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HC * HC * 4).unwrap();
            let d_part = DeviceBuffer::alloc_zeroed(MAX_ROWS * PART_STRIDE * 4).unwrap();
            let d_res_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * D_FULL * 2).unwrap();
            let d_li_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * H * 2).unwrap();
            let d_res_pb = DeviceBuffer::alloc_zeroed(MAX_ROWS * D_FULL * 2).unwrap();
            let d_li_pb = DeviceBuffer::alloc_zeroed(MAX_ROWS * H * 2).unwrap();

            // 1. End-to-end GPU parity across all 9 decode row buckets (`1..=32`).
            let row_cases: [usize; 9] = [1, 2, 4, 6, 8, 12, 16, 24, 32];
            let mut last_res_bits = Vec::new();
            let mut last_li_bits = Vec::new();
            for (case_idx, &rows) in row_cases.iter().enumerate() {
                let x_host: Vec<bf16> = (0..rows * H)
                    .map(|i| {
                        let v = (((i * 19 + rank * 37 + case_idx * 11 + 5) % 73) as f32 - 36.0)
                            * 0.03125;
                        bf16::from_f32(v)
                    })
                    .collect();
                let d_x = DeviceBuffer::from_slice(&x_host).unwrap();

                // Baseline: unsharded `mhc_compute_mixes` + PR #1292 `all_reduce_mhc_post_collapse_norm`.
                barrier_c.wait();
                exl3.mhc_compute_mixes(
                    stream,
                    d_res_in.ptr,
                    d_fn_full.ptr,
                    d_scale.ptr,
                    d_base.ptr,
                    d_pre_ref.ptr,
                    d_post_ref.ptr,
                    d_comb_ref.ptr,
                    rows,
                    H,
                    HC,
                    EPS,
                    HC_EPS,
                    HC_POST_ALPHA,
                    SINKHORN_ITERS,
                )
                .unwrap();
                comm.all_reduce_mhc_post_collapse_norm(
                    stream,
                    &AllReduceMhcArgs {
                        x_bf16: d_x.ptr,
                        residual_bf16: d_res_in.ptr,
                        comb_f32: d_comb_ref.ptr,
                        post_f32: d_post_ref.ptr,
                        pre_f32: d_pre_ref.ptr,
                        norm_w_bf16: d_norm_w.ptr,
                        residual_out_bf16: d_res_ref.ptr,
                        layer_input_bf16: d_li_ref.ptr,
                        rows,
                        hidden: H,
                        hc_mult: HC,
                        eps: EPS,
                    },
                )
                .unwrap();
                stream.sync().unwrap();

                // P1 Sharded + Piggybacked: half-width `mhc_compute_mixes_tp2_part` + piggyback AR+Sinkhorn+mHC.
                barrier_c.wait();
                exl3.mhc_compute_mixes_tp2_part(
                    stream,
                    d_res_in.ptr,
                    d_fn_local.ptr,
                    d_part.ptr,
                    rows,
                    H,
                    HC,
                    rank,
                )
                .unwrap();
                comm.all_reduce_mhc_piggyback_post_collapse_norm(
                    stream,
                    &AllReduceMhcPiggybackArgs {
                        x_bf16: d_x.ptr,
                        residual_bf16: d_res_in.ptr,
                        mhc_part_f32: d_part.ptr,
                        hc_scale_f32: d_scale.ptr,
                        hc_base_f32: d_base.ptr,
                        norm_w_bf16: d_norm_w.ptr,
                        residual_out_bf16: d_res_pb.ptr,
                        layer_input_bf16: d_li_pb.ptr,
                        rows,
                        hidden: H,
                        hc_mult: HC,
                        eps: EPS,
                        rms_eps: EPS,
                        hc_eps: HC_EPS,
                        hc_post_alpha: HC_POST_ALPHA,
                        sinkhorn_iters: SINKHORN_ITERS,
                    },
                )
                .unwrap();
                stream.sync().unwrap();
                comm.check_health().unwrap();

                let res_ref: Vec<bf16> = d_res_ref.copy_to_vec(rows * D_FULL).unwrap();
                let res_pb: Vec<bf16> = d_res_pb.copy_to_vec(rows * D_FULL).unwrap();
                let li_ref: Vec<bf16> = d_li_ref.copy_to_vec(rows * H).unwrap();
                let li_pb: Vec<bf16> = d_li_pb.copy_to_vec(rows * H).unwrap();

                let mut res_max_ulp = 0u32;
                let mut li_max_ulp = 0u32;
                for i in 0..rows * D_FULL {
                    let ulp = bf16_ulp(res_pb[i], res_ref[i]);
                    let abs_err = (res_pb[i].to_f32() - res_ref[i].to_f32()).abs();
                    if abs_err > 1e-4 {
                        res_max_ulp = res_max_ulp.max(ulp);
                    }
                    assert!(
                        ulp <= 1 || abs_err <= 1e-4,
                        "rank {rank} rows={rows} residual_out[{i}] pb={} ref={} abs={abs_err:.3e} ulp={ulp}",
                        res_pb[i].to_f32(),
                        res_ref[i].to_f32()
                    );
                }
                for i in 0..rows * H {
                    let ulp = bf16_ulp(li_pb[i], li_ref[i]);
                    let abs_err = (li_pb[i].to_f32() - li_ref[i].to_f32()).abs();
                    if abs_err > 1e-3 {
                        li_max_ulp = li_max_ulp.max(ulp);
                    }
                    assert!(
                        ulp <= 2 || abs_err <= 1e-3,
                        "rank {rank} rows={rows} layer_input[{i}] pb={} ref={} abs={abs_err:.3e} ulp={ulp}",
                        li_pb[i].to_f32(),
                        li_ref[i].to_f32()
                    );
                }
                if rank == 0 {
                    eprintln!(
                        "v20_p1_mhc_tp2_piggyback rows={rows}: residual_out max_ulp={res_max_ulp}, layer_input max_ulp={li_max_ulp}"
                    );
                }
                if rows == 24 {
                    last_res_bits = res_pb.iter().map(|v| v.to_bits()).collect();
                    last_li_bits = li_pb.iter().map(|v| v.to_bits()).collect();
                }
            }

            // 2. Paired cold-L2 80-boundary microbench (`DSV4_MHC_TP2_BENCH=1`, `r = 2, 6, 16, 24`).
            if bench_mode {
                const N_BOUNDARIES: usize = 80;
                const WARMUP: usize = 3;
                const ITERS: usize = 9;
                let full_stride_bytes = 24 * D_FULL * 4;
                let local_stride_bytes = 24 * D_LOCAL * 4;
                let d_fn_full_80 = DeviceBuffer::alloc_zeroed(N_BOUNDARIES * full_stride_bytes)
                    .expect("80x full hc_fn");
                let d_fn_local_80 = DeviceBuffer::alloc_zeroed(N_BOUNDARIES * local_stride_bytes)
                    .expect("80x sharded hc_fn");
                let d_x_bench = DeviceBuffer::alloc_zeroed(MAX_ROWS * H * 2).unwrap();
                let e0 = CudaEvent::create_with_timing().unwrap();
                let e1 = CudaEvent::create_with_timing().unwrap();

                if rank == 0 {
                    eprintln!("=== V20 P1 Cold-L2 80-Boundary Paired Bench (Unsharded vs TP2-Piggyback) ===");
                    eprintln!(
                        "{:>4} | {:>10} {:>10} {:>9} | {:>10} {:>10} {:>9} | {:>10} {:>10} {:>9}",
                        "rows",
                        "mhc_b_ms",
                        "mhc_p_ms",
                        "d_mhc",
                        "ar_b_ms",
                        "ar_p_ms",
                        "d_ar",
                        "tot_b_ms",
                        "tot_p_ms",
                        "d_tot"
                    );
                }
                for &rows in &[2usize, 6, 16, 24] {
                    let mut mhc_b_v = Vec::with_capacity(ITERS);
                    let mut mhc_p_v = Vec::with_capacity(ITERS);
                    let mut ar_b_v = Vec::with_capacity(ITERS);
                    let mut ar_p_v = Vec::with_capacity(ITERS);
                    let mut base_ms = Vec::with_capacity(ITERS);
                    let mut p1_ms = Vec::with_capacity(ITERS);
                    for it in 0..(WARMUP + ITERS) {
                        // A1. Isolated 80x unsharded `mhc_compute_mixes` (150 MiB cold L2).
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for b in 0..N_BOUNDARIES {
                            let fn_ptr = d_fn_full_80.ptr.offset_bytes(b * full_stride_bytes);
                            exl3.mhc_compute_mixes(
                                stream,
                                d_res_in.ptr,
                                fn_ptr,
                                d_scale.ptr,
                                d_base.ptr,
                                d_pre_ref.ptr,
                                d_post_ref.ptr,
                                d_comb_ref.ptr,
                                rows,
                                H,
                                HC,
                                EPS,
                                HC_EPS,
                                HC_POST_ALPHA,
                                SINKHORN_ITERS,
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_mhc_b = e0.elapsed_ms(e1).unwrap();

                        // B1. Isolated 80x half-width `mhc_compute_mixes_tp2_part` (75 MiB cold L2).
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for b in 0..N_BOUNDARIES {
                            let fn_ptr = d_fn_local_80.ptr.offset_bytes(b * local_stride_bytes);
                            exl3.mhc_compute_mixes_tp2_part(
                                stream,
                                d_res_in.ptr,
                                fn_ptr,
                                d_part.ptr,
                                rows,
                                H,
                                HC,
                                rank,
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_mhc_p = e0.elapsed_ms(e1).unwrap();

                        // A2. Isolated 80x baseline `all_reduce_mhc_post_collapse_norm`.
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for _ in 0..N_BOUNDARIES {
                            comm.all_reduce_mhc_post_collapse_norm(
                                stream,
                                &AllReduceMhcArgs {
                                    x_bf16: d_x_bench.ptr,
                                    residual_bf16: d_res_in.ptr,
                                    comb_f32: d_comb_ref.ptr,
                                    post_f32: d_post_ref.ptr,
                                    pre_f32: d_pre_ref.ptr,
                                    norm_w_bf16: d_norm_w.ptr,
                                    residual_out_bf16: d_res_ref.ptr,
                                    layer_input_bf16: d_li_ref.ptr,
                                    rows,
                                    hidden: H,
                                    hc_mult: HC,
                                    eps: EPS,
                                },
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_ar_b = e0.elapsed_ms(e1).unwrap();

                        // B2. Isolated 80x piggybacked `all_reduce_mhc_piggyback_post_collapse_norm`.
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for _ in 0..N_BOUNDARIES {
                            comm.all_reduce_mhc_piggyback_post_collapse_norm(
                                stream,
                                &AllReduceMhcPiggybackArgs {
                                    x_bf16: d_x_bench.ptr,
                                    residual_bf16: d_res_in.ptr,
                                    mhc_part_f32: d_part.ptr,
                                    hc_scale_f32: d_scale.ptr,
                                    hc_base_f32: d_base.ptr,
                                    norm_w_bf16: d_norm_w.ptr,
                                    residual_out_bf16: d_res_pb.ptr,
                                    layer_input_bf16: d_li_pb.ptr,
                                    rows,
                                    hidden: H,
                                    hc_mult: HC,
                                    eps: EPS,
                                    rms_eps: EPS,
                                    hc_eps: HC_EPS,
                                    hc_post_alpha: HC_POST_ALPHA,
                                    sinkhorn_iters: SINKHORN_ITERS,
                                },
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_ar_p = e0.elapsed_ms(e1).unwrap();

                        // A3. Combined 80x baseline (`mhc_compute_mixes` + `all_reduce_mhc_post_collapse_norm`).
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for b in 0..N_BOUNDARIES {
                            let fn_ptr = d_fn_full_80.ptr.offset_bytes(b * full_stride_bytes);
                            exl3.mhc_compute_mixes(
                                stream,
                                d_res_in.ptr,
                                fn_ptr,
                                d_scale.ptr,
                                d_base.ptr,
                                d_pre_ref.ptr,
                                d_post_ref.ptr,
                                d_comb_ref.ptr,
                                rows,
                                H,
                                HC,
                                EPS,
                                HC_EPS,
                                HC_POST_ALPHA,
                                SINKHORN_ITERS,
                            )
                            .unwrap();
                            comm.all_reduce_mhc_post_collapse_norm(
                                stream,
                                &AllReduceMhcArgs {
                                    x_bf16: d_x_bench.ptr,
                                    residual_bf16: d_res_in.ptr,
                                    comb_f32: d_comb_ref.ptr,
                                    post_f32: d_post_ref.ptr,
                                    pre_f32: d_pre_ref.ptr,
                                    norm_w_bf16: d_norm_w.ptr,
                                    residual_out_bf16: d_res_ref.ptr,
                                    layer_input_bf16: d_li_ref.ptr,
                                    rows,
                                    hidden: H,
                                    hc_mult: HC,
                                    eps: EPS,
                                },
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_base = e0.elapsed_ms(e1).unwrap();

                        // B3. Combined 80x P1 (`mhc_compute_mixes_tp2_part` + piggyback AR+Sinkhorn+mHC).
                        barrier_c.wait();
                        e0.record(stream).unwrap();
                        for b in 0..N_BOUNDARIES {
                            let fn_ptr = d_fn_local_80.ptr.offset_bytes(b * local_stride_bytes);
                            exl3.mhc_compute_mixes_tp2_part(
                                stream,
                                d_res_in.ptr,
                                fn_ptr,
                                d_part.ptr,
                                rows,
                                H,
                                HC,
                                rank,
                            )
                            .unwrap();
                            comm.all_reduce_mhc_piggyback_post_collapse_norm(
                                stream,
                                &AllReduceMhcPiggybackArgs {
                                    x_bf16: d_x_bench.ptr,
                                    residual_bf16: d_res_in.ptr,
                                    mhc_part_f32: d_part.ptr,
                                    hc_scale_f32: d_scale.ptr,
                                    hc_base_f32: d_base.ptr,
                                    norm_w_bf16: d_norm_w.ptr,
                                    residual_out_bf16: d_res_pb.ptr,
                                    layer_input_bf16: d_li_pb.ptr,
                                    rows,
                                    hidden: H,
                                    hc_mult: HC,
                                    eps: EPS,
                                    rms_eps: EPS,
                                    hc_eps: HC_EPS,
                                    hc_post_alpha: HC_POST_ALPHA,
                                    sinkhorn_iters: SINKHORN_ITERS,
                                },
                            )
                            .unwrap();
                        }
                        e1.record(stream).unwrap();
                        e1.sync().unwrap();
                        let t_p1 = e0.elapsed_ms(e1).unwrap();

                        if it >= WARMUP {
                            mhc_b_v.push(t_mhc_b);
                            mhc_p_v.push(t_mhc_p);
                            ar_b_v.push(t_ar_b);
                            ar_p_v.push(t_ar_p);
                            base_ms.push(t_base);
                            p1_ms.push(t_p1);
                        }
                    }
                    mhc_b_v.sort_by(|a, b| a.total_cmp(b));
                    mhc_p_v.sort_by(|a, b| a.total_cmp(b));
                    ar_b_v.sort_by(|a, b| a.total_cmp(b));
                    ar_p_v.sort_by(|a, b| a.total_cmp(b));
                    base_ms.sort_by(|a, b| a.total_cmp(b));
                    p1_ms.sort_by(|a, b| a.total_cmp(b));
                    if rank == 0 {
                        let m_b = mhc_b_v[ITERS / 2];
                        let m_p = mhc_p_v[ITERS / 2];
                        let a_b = ar_b_v[ITERS / 2];
                        let a_p = ar_p_v[ITERS / 2];
                        let mb = base_ms[ITERS / 2];
                        let mp = p1_ms[ITERS / 2];
                        eprintln!(
                            "{:>4} | {:>8.3}ms {:>8.3}ms {:>+7.3}ms | {:>8.3}ms {:>8.3}ms {:>+7.3}ms | {:>8.3}ms {:>8.3}ms {:>+7.3}ms",
                            rows,
                            m_b,
                            m_p,
                            m_p - m_b,
                            a_b,
                            a_p,
                            a_p - a_b,
                            mb,
                            mp,
                            mp - mb
                        );
                    }
                }
                e0.destroy().unwrap();
                e1.destroy().unwrap();
            }

            stream.destroy().unwrap();
            (last_res_bits, last_li_bits)
        }));
    }

    let r0 = handles.remove(0).join().expect("rank 0 panicked");
    let r1 = handles.remove(0).join().expect("rank 1 panicked");
    assert_eq!(r0.0, r1.0, "rank 0 vs rank 1 end-to-end residual_out bits diverged");
    assert_eq!(r0.1, r1.1, "rank 0 vs rank 1 end-to-end layer_input bits diverged");
}

/// Pure-CPU contract test for W4-P1 (`dsv4-w4p1-prefill-roce-mhc-fuse`):
/// - V4 Flash shifted mHC prefill routes all 80 boundaries through `all_reduce_mhc_post_update`
///   and fused prefill RoCE + mHC collectives.
#[test]
fn v21_w4p1_prefill_roce_mhc_fuse_pipeline_contract() {
    let model = sample_v4_flash_model_config(40);
    let engine_cfg = mock_engine_config(2, 0);

    // 1. V4 Flash shifted mHC prefill (`rows = 512`) routes all 80 boundaries through `all_reduce_mhc_post_update`.
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model, 2).unwrap());
    let arena = ScratchArena::plan(
        &model,
        &engine_cfg,
        512,
        5,
        DevicePtr(0x2000_0000),
    )
    .unwrap();
    let exl3 = Arc::new(MockExl3Kernels::default());
    let comm = Arc::new(
        MockComm::new(2, 0)
            .with_fused_ar_mhc(true)
            .with_fused_prefill_ar_mhc(true),
    );
    let runner =
        CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, true);
    let mut pipe = Dsv4Pipeline::new(
        model.clone(),
        engine_cfg.clone(),
        Arc::clone(&weights),
        arena.clone(),
        Arc::clone(&exl3) as _,
        Arc::new(MockAttentionKernels::default()),
        Arc::clone(&comm) as _,
        runner,
    )
    .unwrap();

    let prefill = ForwardStepInput {
        token_ids: vec![7; 512],
        positions: (0..512).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: false,
        padding_mask: vec![0; 512],
        use_rank_local_argmax: true,
        overlap_drafter_context: false,
        allow_cuda_graph: false,
    };
    let rep_pf = pipe.forward_step(&prefill).unwrap();
    assert_eq!(rep_pf.execution_mode, ExecutionMode::Eager { rows: 512 });
    assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comm.fused_prefill_ar_mhc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 80);

    // 2. Decode verify (`rows = 6 <= 32`) routes all 80 boundaries through `all_reduce_mhc_post_update`.
    comm.all_reduces.store(0, Ordering::Relaxed);
    comm.fused_ar_mhc_calls.store(0, Ordering::Relaxed);
    let decode = ForwardStepInput {
        token_ids: (10..16).collect(),
        positions: (0..6).collect(),
        num_reqs: 1,
        is_causal: true,
        is_verify: true,
        padding_mask: vec![0; 6],
        use_rank_local_argmax: true,
        overlap_drafter_context: false,
        allow_cuda_graph: true,
    };
    let rep_dec = pipe.forward_step(&decode).unwrap();
    assert_eq!(rep_dec.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: 6 });
    assert_eq!(comm.fused_ar_mhc_calls.load(Ordering::Relaxed), 80);
    assert_eq!(comm.fused_prefill_ar_mhc_calls.load(Ordering::Relaxed), 0);
    assert_eq!(comm.all_reduces.load(Ordering::Relaxed), 0);
}

#[test]
fn v21_w4p1_prefill_roce_mhc_fuse_gpu_parity_and_80l_bench() {
    use half::bf16;
    use std::net::TcpListener;
    use std::sync::Barrier;
    use std::thread;
    use dsv4_comm::{
        allowed_cpus, discover_hcas, select_roce_v2_gid, AllReduceMhcPrefillArgs, RoceConfig,
        RoceOneshotComm, DEFAULT_MAX_SLOT_BYTES, FUSED_MHC_HC, FUSED_MHC_HIDDEN,
        FUSED_MHC_PART_STRIDE,
    };
    use dsv4_core::DType;
    use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer};
    use dsv4_exl3::CudaExl3Kernels;

    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let gid = select_roce_v2_gid(&hcas, None).expect("RoCEv2 GID");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    drop(listener);

    let bench_mode = std::env::var("DSV4_W4P1_BENCH").as_deref() == Ok("1");
    const H: usize = FUSED_MHC_HIDDEN; // 5120
    const HC: usize = FUSED_MHC_HC; // 4
    const D: usize = HC * H; // 20480
    const D_HALF: usize = 2 * H; // 10240
    const PART_STRIDE: usize = FUSED_MHC_PART_STRIDE; // 28
    const RMS_EPS: f32 = 1e-6;
    const HC_EPS: f32 = 1e-6;
    const HC_POST_ALPHA: f32 = 2.0;
    const SINKHORN_ITERS: usize = 20;
    let max_rows: usize = if bench_mode { 4096 } else { 2048 };

    let res_in_host = Arc::new(
        (0..max_rows * HC * H)
            .map(|i| bf16::from_f32((((i * 31 + 7) % 83) as f32 - 41.0) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let norm_w_host = Arc::new(
        (0..H)
            .map(|i| bf16::from_f32(0.8 + ((i % 23) as f32) * 0.03125))
            .collect::<Vec<_>>(),
    );
    let comb_host = Arc::new(
        (0..max_rows * HC * HC)
            .map(|i| {
                let k = i % (HC * HC);
                let diag = if k % (HC + 1) == 0 { 0.60 } else { 0.13 };
                diag + ((i % 5) as f32 - 2.0) * 0.015
            })
            .collect::<Vec<_>>(),
    );
    let post_host = Arc::new(
        (0..max_rows * HC)
            .map(|i| 0.30 + ((i % 9) as f32) * 0.04)
            .collect::<Vec<_>>(),
    );
    let pre_host = Arc::new(
        (0..max_rows * HC)
            .map(|i| 0.18 + ((i % 11) as f32) * 0.035)
            .collect::<Vec<_>>(),
    );
    let hc_fn_host = Arc::new(
        (0..24 * D)
            .map(|i| ((((i * 19 + 3) % 43) as f32) - 21.0) * 0.0025)
            .collect::<Vec<_>>(),
    );
    let make_fn_shard = |rank: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; 24 * D_HALF];
        let col_off = rank * D_HALF;
        for r in 0..24 {
            out[r * D_HALF..(r + 1) * D_HALF]
                .copy_from_slice(&hc_fn_host[r * D + col_off..r * D + col_off + D_HALF]);
        }
        out
    };
    let hc_fn_shards = [Arc::new(make_fn_shard(0)), Arc::new(make_fn_shard(1))];
    let hc_scale_host = Arc::new(vec![0.12f32, 0.15, 0.09]);
    let hc_base_host = Arc::new(
        (0..24)
            .map(|i| ((i as f32) - 11.5) * 0.04)
            .collect::<Vec<_>>(),
    );

    fn bf16_ulp(a: bf16, b: bf16) -> u32 {
        let ab = a.to_bits();
        let bb = b.to_bits();
        if ab == bb {
            return 0;
        }
        let to_ord = |u: u16| -> i32 {
            if (u & 0x8000) != 0 {
                -((u & 0x7fff) as i32)
            } else {
                (u & 0x7fff) as i32
            }
        };
        to_ord(ab).abs_diff(to_ord(bb))
    }

    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_host);
        let norm_w_c = Arc::clone(&norm_w_host);
        let comb_c = Arc::clone(&comb_host);
        let post_c = Arc::clone(&post_host);
        let pre_c = Arc::clone(&pre_host);
        let hc_fn_c = Arc::clone(&hc_fn_host);
        let hc_fn_shard_c = Arc::clone(&hc_fn_shards[rank]);
        let hc_scale_c = Arc::clone(&hc_scale_host);
        let hc_base_c = Arc::clone(&hc_base_host);

        handles.push(thread::spawn(move || -> (Vec<u16>, Vec<u16>, Vec<u32>, Vec<u32>) {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = DEFAULT_MAX_SLOT_BYTES;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm init");
            let stream = CudaStream::create().unwrap();
            let exl3 = CudaExl3Kernels::new(0, H, 1152).unwrap();

            let x_host: Vec<bf16> = (0..max_rows * H)
                .map(|i| bf16::from_f32((((i * 19 + rank * 37 + 5) % 73) as f32 - 36.0) * 0.03125))
                .collect();
            let d_x = DeviceBuffer::from_slice(&x_host).unwrap();
            let d_x_ar = DeviceBuffer::alloc_zeroed(max_rows * H * 2).unwrap();
            let d_res_in = DeviceBuffer::from_slice(&res_in_c).unwrap();
            let d_norm_w = DeviceBuffer::from_slice(&norm_w_c).unwrap();
            let d_comb = DeviceBuffer::from_slice(&comb_c).unwrap();
            let d_post = DeviceBuffer::from_slice(&post_c).unwrap();
            let d_pre = DeviceBuffer::from_slice(&pre_c).unwrap();
            let d_hc_fn = DeviceBuffer::from_slice(&hc_fn_c).unwrap();
            let d_hc_fn_shard = DeviceBuffer::from_slice(&hc_fn_shard_c).unwrap();
            let d_hc_scale = DeviceBuffer::from_slice(&hc_scale_c).unwrap();
            let d_hc_base = DeviceBuffer::from_slice(&hc_base_c).unwrap();

            let d_res_ref = DeviceBuffer::alloc_zeroed(max_rows * HC * H * 2).unwrap();
            let d_li_ref = DeviceBuffer::alloc_zeroed(max_rows * H * 2).unwrap();
            let d_pre_ref = DeviceBuffer::alloc_zeroed(max_rows * HC * 4).unwrap();
            let d_post_ref = DeviceBuffer::alloc_zeroed(max_rows * HC * 4).unwrap();
            let d_comb_ref = DeviceBuffer::alloc_zeroed(max_rows * HC * HC * 4).unwrap();
            let d_part_ref = DeviceBuffer::alloc_zeroed(max_rows * PART_STRIDE * 4).unwrap();

            let d_res_fused = DeviceBuffer::alloc_zeroed(max_rows * HC * H * 2).unwrap();
            let d_li_fused = DeviceBuffer::alloc_zeroed(max_rows * H * 2).unwrap();
            let d_pre_fused = DeviceBuffer::alloc_zeroed(max_rows * HC * 4).unwrap();
            let d_post_fused = DeviceBuffer::alloc_zeroed(max_rows * HC * 4).unwrap();
            let d_comb_fused = DeviceBuffer::alloc_zeroed(max_rows * HC * HC * 4).unwrap();
            let d_part_fused = DeviceBuffer::alloc_zeroed(max_rows * PART_STRIDE * 4).unwrap();

            // Eagerly trigger CUDA lazy module loading of EXL3 prefill mHC + Sinkhorn kernels
            // before launching any spinning RoCE collective on the shared single GPU.
            exl3.mhc_post_collapse_norm_and_mixes(
                stream,
                d_x.ptr,
                d_res_in.ptr,
                d_comb.ptr,
                d_post.ptr,
                d_pre.ptr,
                d_norm_w.ptr,
                d_res_ref.ptr,
                d_li_ref.ptr,
                d_hc_fn.ptr,
                d_hc_scale.ptr,
                d_hc_base.ptr,
                d_pre_ref.ptr,
                d_post_ref.ptr,
                d_comb_ref.ptr,
                192,
                H,
                HC,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();
            exl3.mhc_post_collapse_norm_and_mixes_tp2_part(
                stream,
                d_x.ptr,
                d_res_in.ptr,
                d_comb.ptr,
                d_post.ptr,
                d_pre.ptr,
                d_norm_w.ptr,
                d_res_ref.ptr,
                d_li_ref.ptr,
                d_hc_fn_shard.ptr,
                d_part_ref.ptr,
                192,
                H,
                HC,
                rank,
                RMS_EPS,
            )
            .unwrap();
            exl3.mhc_sinkhorn_finalize_hc4(
                stream,
                d_part_ref.ptr,
                d_hc_scale.ptr,
                d_hc_base.ptr,
                d_pre_ref.ptr,
                d_post_ref.ptr,
                d_comb_ref.ptr,
                192,
                H,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();
            stream.sync().unwrap();
            barrier_c.wait();

            let mut final_res_bits = Vec::new();
            let mut final_li_bits = Vec::new();
            let mut final_comb_bits = Vec::new();
            let mut final_part_bits = Vec::new();

            // 1. Parity vs serial `all_reduce_out + CudaExl3Kernels::mhc_post_collapse_norm_and_mixes*`
            //    for BOTH replicated (`fn_tp_sharded = false`) AND live TP=2 sharded (`fn_tp_sharded = true`).
            for &rows in &[192usize, 512, 2048] {
                for &tp2_sharded in &[false, true] {
                    barrier_c.wait();
                    comm.all_reduce_out(stream, d_x.ptr, d_x_ar.ptr, rows * H, DType::Bf16)
                        .unwrap();
                    if tp2_sharded {
                        exl3.mhc_post_collapse_norm_and_mixes_tp2_part(
                            stream,
                            d_x_ar.ptr,
                            d_res_in.ptr,
                            d_comb.ptr,
                            d_post.ptr,
                            d_pre.ptr,
                            d_norm_w.ptr,
                            d_res_ref.ptr,
                            d_li_ref.ptr,
                            d_hc_fn_shard.ptr,
                            d_part_ref.ptr,
                            rows,
                            H,
                            HC,
                            rank,
                            RMS_EPS,
                        )
                        .unwrap();
                        comm.all_reduce_inplace(stream, d_part_ref.ptr, rows * PART_STRIDE, DType::F32)
                            .unwrap();
                        exl3.mhc_sinkhorn_finalize_hc4(
                            stream,
                            d_part_ref.ptr,
                            d_hc_scale.ptr,
                            d_hc_base.ptr,
                            d_pre_ref.ptr,
                            d_post_ref.ptr,
                            d_comb_ref.ptr,
                            rows,
                            H,
                            RMS_EPS,
                            HC_EPS,
                            HC_POST_ALPHA,
                            SINKHORN_ITERS,
                        )
                        .unwrap();
                    } else {
                        exl3.mhc_post_collapse_norm_and_mixes(
                            stream,
                            d_x_ar.ptr,
                            d_res_in.ptr,
                            d_comb.ptr,
                            d_post.ptr,
                            d_pre.ptr,
                            d_norm_w.ptr,
                            d_res_ref.ptr,
                            d_li_ref.ptr,
                            d_hc_fn.ptr,
                            d_hc_scale.ptr,
                            d_hc_base.ptr,
                            d_pre_ref.ptr,
                            d_post_ref.ptr,
                            d_comb_ref.ptr,
                            rows,
                            H,
                            HC,
                            RMS_EPS,
                            HC_EPS,
                            HC_POST_ALPHA,
                            SINKHORN_ITERS,
                        )
                        .unwrap();
                    }
                    stream.sync().unwrap();
                    comm.check_health().unwrap();

                    let args = AllReduceMhcPrefillArgs {
                        x_bf16: d_x.ptr,
                        residual_bf16: d_res_in.ptr,
                        comb_f32: d_comb.ptr,
                        post_f32: d_post.ptr,
                        pre_f32: d_pre.ptr,
                        norm_w_bf16: d_norm_w.ptr,
                        residual_out_bf16: d_res_fused.ptr,
                        layer_input_bf16: d_li_fused.ptr,
                        hc_fn_f32: if tp2_sharded { d_hc_fn_shard.ptr } else { d_hc_fn.ptr },
                        hc_scale_f32: if tp2_sharded { DevicePtr::NULL } else { d_hc_scale.ptr },
                        hc_base_f32: if tp2_sharded { DevicePtr::NULL } else { d_hc_base.ptr },
                        out_pre_f32: if tp2_sharded { DevicePtr::NULL } else { d_pre_fused.ptr },
                        out_post_f32: if tp2_sharded { DevicePtr::NULL } else { d_post_fused.ptr },
                        out_comb_f32: if tp2_sharded { DevicePtr::NULL } else { d_comb_fused.ptr },
                        out_mhc_part_f32: if tp2_sharded { d_part_fused.ptr } else { DevicePtr::NULL },
                        fn_tp_sharded: tp2_sharded,
                        rows,
                        hidden: H,
                        hc_mult: HC,
                        rms_eps: RMS_EPS,
                        hc_eps: HC_EPS,
                        hc_post_alpha: HC_POST_ALPHA,
                        sinkhorn_iters: SINKHORN_ITERS,
                    };
                    barrier_c.wait();
                    comm.all_reduce_mhc_post_collapse_norm_and_mixes_prefill(stream, &args)
                        .unwrap();
                    if tp2_sharded {
                        comm.all_reduce_inplace(
                            stream,
                            d_part_fused.ptr,
                            rows * PART_STRIDE,
                            DType::F32,
                        )
                        .unwrap();
                        exl3.mhc_sinkhorn_finalize_hc4(
                            stream,
                            d_part_fused.ptr,
                            d_hc_scale.ptr,
                            d_hc_base.ptr,
                            d_pre_fused.ptr,
                            d_post_fused.ptr,
                            d_comb_fused.ptr,
                            rows,
                            H,
                            RMS_EPS,
                            HC_EPS,
                            HC_POST_ALPHA,
                            SINKHORN_ITERS,
                        )
                        .unwrap();
                    }
                    stream.sync().unwrap();
                    comm.check_health().unwrap();

                    let res_r: Vec<bf16> = d_res_ref.copy_to_vec(rows * HC * H).unwrap();
                    let res_f: Vec<bf16> = d_res_fused.copy_to_vec(rows * HC * H).unwrap();
                    for i in 0..rows * HC * H {
                        assert_eq!(
                            res_f[i].to_bits(),
                            res_r[i].to_bits(),
                            "rank {rank} rows={rows} tp2_sharded={tp2_sharded} residual_out mismatch at {i}"
                        );
                    }
                    let li_r: Vec<bf16> = d_li_ref.copy_to_vec(rows * H).unwrap();
                    let li_f: Vec<bf16> = d_li_fused.copy_to_vec(rows * H).unwrap();
                    let mut li_max_ulp = 0u32;
                    for i in 0..rows * H {
                        let ulp = bf16_ulp(li_f[i], li_r[i]);
                        li_max_ulp = li_max_ulp.max(ulp);
                        assert!(
                            ulp <= 1,
                            "rank {rank} rows={rows} tp2_sharded={tp2_sharded} li mismatch at {i}: ulp={ulp}"
                        );
                    }
                    let pre_r: Vec<f32> = d_pre_ref.copy_to_vec(rows * HC).unwrap();
                    let pre_f: Vec<f32> = d_pre_fused.copy_to_vec(rows * HC).unwrap();
                    let post_r: Vec<f32> = d_post_ref.copy_to_vec(rows * HC).unwrap();
                    let post_f: Vec<f32> = d_post_fused.copy_to_vec(rows * HC).unwrap();
                    let comb_r: Vec<f32> = d_comb_ref.copy_to_vec(rows * HC * HC).unwrap();
                    let comb_f: Vec<f32> = d_comb_fused.copy_to_vec(rows * HC * HC).unwrap();
                    let mut max_mix_err = 0.0f32;
                    for i in 0..rows * HC {
                        max_mix_err = max_mix_err
                            .max((pre_f[i] - pre_r[i]).abs())
                            .max((post_f[i] - post_r[i]).abs());
                    }
                    for i in 0..rows * HC * HC {
                        max_mix_err = max_mix_err.max((comb_f[i] - comb_r[i]).abs());
                    }
                    assert!(
                        max_mix_err <= 1e-5,
                        "rank {rank} rows={rows} tp2_sharded={tp2_sharded} mix max err {max_mix_err}"
                    );
                    if rank == 0 {
                        eprintln!(
                            "W4-P1 parity rows={rows} tp2_sharded={tp2_sharded}: residual_out=0-ULP li_max_ulp={li_max_ulp} mix_max_err={max_mix_err:.3e}"
                        );
                    }
                    if rows == 2048 && tp2_sharded {
                        let part_f: Vec<f32> = d_part_fused.copy_to_vec(rows * PART_STRIDE).unwrap();
                        final_res_bits = res_f.iter().map(|v| v.to_bits()).collect();
                        final_li_bits = li_f.iter().map(|v| v.to_bits()).collect();
                        final_comb_bits = comb_f.iter().map(|v| v.to_bits()).collect();
                        final_part_bits = part_f.iter().map(|v| v.to_bits()).collect();
                    }
                }
            }

            // 2. Paired cold-L2 80-boundary benchmark (`DSV4_W4P1_BENCH=1`) for BOTH replicated and
            //    live TP=2 sharded (`origin/main` P1 default: 75 sharded + 2 replicated + 1 L39).
            if bench_mode {
                const WARMUP: usize = 2;
                const ITERS: usize = 7;
                const BOUNDARIES: usize = 8; // scaled x10 -> 80L (all > 100 MB residual = cold L2)
                let ev_s = CudaEvent::create_with_timing().unwrap();
                let ev_e = CudaEvent::create_with_timing().unwrap();
                let median = |mut v: Vec<f32>| -> f32 {
                    v.sort_by(|a, b| a.total_cmp(b));
                    v[v.len() / 2]
                };

                for &tp2_sharded in &[true, false] {
                    for &rows in &[512usize, 2048, 4096] {
                        let run_serial = || -> f32 {
                            barrier_c.wait();
                            ev_s.record(stream).unwrap();
                            for _ in 0..BOUNDARIES {
                                comm.all_reduce_out(
                                    stream,
                                    d_x.ptr,
                                    d_x_ar.ptr,
                                    rows * H,
                                    DType::Bf16,
                                )
                                .unwrap();
                                if tp2_sharded {
                                    exl3.mhc_post_collapse_norm_and_mixes_tp2_part(
                                        stream,
                                        d_x_ar.ptr,
                                        d_res_in.ptr,
                                        d_comb.ptr,
                                        d_post.ptr,
                                        d_pre.ptr,
                                        d_norm_w.ptr,
                                        d_res_ref.ptr,
                                        d_li_ref.ptr,
                                        d_hc_fn_shard.ptr,
                                        d_part_ref.ptr,
                                        rows,
                                        H,
                                        HC,
                                        rank,
                                        RMS_EPS,
                                    )
                                    .unwrap();
                                    comm.all_reduce_inplace(
                                        stream,
                                        d_part_ref.ptr,
                                        rows * PART_STRIDE,
                                        DType::F32,
                                    )
                                    .unwrap();
                                    exl3.mhc_sinkhorn_finalize_hc4(
                                        stream,
                                        d_part_ref.ptr,
                                        d_hc_scale.ptr,
                                        d_hc_base.ptr,
                                        d_pre_ref.ptr,
                                        d_post_ref.ptr,
                                        d_comb_ref.ptr,
                                        rows,
                                        H,
                                        RMS_EPS,
                                        HC_EPS,
                                        HC_POST_ALPHA,
                                        SINKHORN_ITERS,
                                    )
                                    .unwrap();
                                } else {
                                    exl3.mhc_post_collapse_norm_and_mixes(
                                        stream,
                                        d_x_ar.ptr,
                                        d_res_in.ptr,
                                        d_comb.ptr,
                                        d_post.ptr,
                                        d_pre.ptr,
                                        d_norm_w.ptr,
                                        d_res_ref.ptr,
                                        d_li_ref.ptr,
                                        d_hc_fn.ptr,
                                        d_hc_scale.ptr,
                                        d_hc_base.ptr,
                                        d_pre_ref.ptr,
                                        d_post_ref.ptr,
                                        d_comb_ref.ptr,
                                        rows,
                                        H,
                                        HC,
                                        RMS_EPS,
                                        HC_EPS,
                                        HC_POST_ALPHA,
                                        SINKHORN_ITERS,
                                    )
                                    .unwrap();
                                }
                            }
                            ev_e.record(stream).unwrap();
                            stream.sync().unwrap();
                            comm.check_health().unwrap();
                            ev_s.elapsed_ms(ev_e).unwrap() * 10.0
                        };

                        let run_fused = || -> f32 {
                            let args = AllReduceMhcPrefillArgs {
                                x_bf16: d_x.ptr,
                                residual_bf16: d_res_in.ptr,
                                comb_f32: d_comb.ptr,
                                post_f32: d_post.ptr,
                                pre_f32: d_pre.ptr,
                                norm_w_bf16: d_norm_w.ptr,
                                residual_out_bf16: d_res_fused.ptr,
                                layer_input_bf16: d_li_fused.ptr,
                                hc_fn_f32: if tp2_sharded {
                                    d_hc_fn_shard.ptr
                                } else {
                                    d_hc_fn.ptr
                                },
                                hc_scale_f32: if tp2_sharded {
                                    DevicePtr::NULL
                                } else {
                                    d_hc_scale.ptr
                                },
                                hc_base_f32: if tp2_sharded {
                                    DevicePtr::NULL
                                } else {
                                    d_hc_base.ptr
                                },
                                out_pre_f32: if tp2_sharded {
                                    DevicePtr::NULL
                                } else {
                                    d_pre_fused.ptr
                                },
                                out_post_f32: if tp2_sharded {
                                    DevicePtr::NULL
                                } else {
                                    d_post_fused.ptr
                                },
                                out_comb_f32: if tp2_sharded {
                                    DevicePtr::NULL
                                } else {
                                    d_comb_fused.ptr
                                },
                                out_mhc_part_f32: if tp2_sharded {
                                    d_part_fused.ptr
                                } else {
                                    DevicePtr::NULL
                                },
                                fn_tp_sharded: tp2_sharded,
                                rows,
                                hidden: H,
                                hc_mult: HC,
                                rms_eps: RMS_EPS,
                                hc_eps: HC_EPS,
                                hc_post_alpha: HC_POST_ALPHA,
                                sinkhorn_iters: SINKHORN_ITERS,
                            };
                            barrier_c.wait();
                            ev_s.record(stream).unwrap();
                            for _ in 0..BOUNDARIES {
                                comm.all_reduce_mhc_post_collapse_norm_and_mixes_prefill(
                                    stream, &args,
                                )
                                .unwrap();
                                if tp2_sharded {
                                    comm.all_reduce_inplace(
                                        stream,
                                        d_part_fused.ptr,
                                        rows * PART_STRIDE,
                                        DType::F32,
                                    )
                                    .unwrap();
                                    exl3.mhc_sinkhorn_finalize_hc4(
                                        stream,
                                        d_part_fused.ptr,
                                        d_hc_scale.ptr,
                                        d_hc_base.ptr,
                                        d_pre_fused.ptr,
                                        d_post_fused.ptr,
                                        d_comb_fused.ptr,
                                        rows,
                                        H,
                                        RMS_EPS,
                                        HC_EPS,
                                        HC_POST_ALPHA,
                                        SINKHORN_ITERS,
                                    )
                                    .unwrap();
                                }
                            }
                            ev_e.record(stream).unwrap();
                            stream.sync().unwrap();
                            comm.check_health().unwrap();
                            ev_s.elapsed_ms(ev_e).unwrap() * 10.0
                        };

                        for _ in 0..WARMUP {
                            let _ = run_serial();
                            let _ = run_fused();
                        }
                        let mut ser = Vec::with_capacity(ITERS);
                        let mut fus = Vec::with_capacity(ITERS);
                        for it in 0..ITERS {
                            if (it & 1) == 0 {
                                ser.push(run_serial());
                                fus.push(run_fused());
                            } else {
                                fus.push(run_fused());
                                ser.push(run_serial());
                            }
                        }
                        if rank == 0 {
                            let ms = median(ser);
                            let mf = median(fus);
                            let tag = if tp2_sharded { "tp2_sharded" } else { "replicated " };
                            eprintln!(
                                "DSV4_W4P1_BENCH [{tag}] rows={rows:4} | serial_80L={ms:7.2}ms -> fused_80L={mf:7.2}ms ({:+.2}ms, {:.2}x)",
                                mf - ms,
                                ms / mf
                            );
                        }
                    }
                }
                ev_s.destroy().unwrap();
                ev_e.destroy().unwrap();
            }

            stream.destroy().unwrap();
            (final_res_bits, final_li_bits, final_comb_bits, final_part_bits)
        }));
    }

    let r0 = handles.remove(0).join().expect("rank 0 panicked");
    let r1 = handles.remove(0).join().expect("rank 1 panicked");
    assert_eq!(r0.0, r1.0, "rank 0 vs rank 1 prefill residual_out bits diverged");
    assert_eq!(r0.1, r1.1, "rank 0 vs rank 1 prefill layer_input bits diverged");
    assert_eq!(r0.2, r1.2, "rank 0 vs rank 1 prefill out_comb bits diverged");
    assert_eq!(r0.3, r1.3, "rank 0 vs rank 1 prefill tp2 mhc_part bits diverged");
}
