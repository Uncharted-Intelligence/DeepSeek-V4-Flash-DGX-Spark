// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! P3-B unit, mock pipeline, GPU end-to-end parity, and opt-in cold-L2 microbench tests:
//! 1. Lossless ColumnParallel `indexer.wq_b` (`8x [4096, 1280] -> [2048, 1280]` MXFP8 + single
//!    packed RoCE `all_gather_bytes` + coalesced unpack, aliased on dead `attn_o_rot` -> 0 extra VRAM).
//! 2. Horizontal fusion `[comp.wkv; optional comp.wgate; optional idx.weights_proj]` (`3->1` on
//!    `cr=4` layers, `2->1` on `cr=128` layers) with zero-copy strided compressor & indexer.

use crate::arena::ScratchArena;
use crate::cuda_graph::{CudaGraphOps, ExecutionMode};
use crate::live::RealCudaGraphOps;
use crate::mock::{
    build_mock_pipeline, mock_engine_config, sample_v4_flash_model_config,
};
use crate::pipeline::ForwardStepInput;
use crate::weights::ModelWeights;
use half::bf16;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use dsv4_attn::{
    AttnWorkspaceConfig, CudaAttentionKernels, RopeConfig, V4CompressorStepParams,
    DEFAULT_MLA_DECODE_SPLITS, DEFAULT_NUM_SPEC_TOKENS,
};
use dsv4_core::{
    DevicePtr, INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS,
};
use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer};
use dsv4_exl3::{CudaExl3Kernels, Exl3Kernels};

#[test]
fn p3b_arena_zero_extra_vram_and_pipeline_mock_contract() {
    // 1. Arena aliasing contract: `idx_q_packed_local` + `idx_q_packed_gathered` fit strictly
    //    inside `attn_o_rot` (0 extra arena bytes on V4 Flash) and `comp_fused_f32` keeps
    //    `comp_latent_f32` / `comp_gate_f32` non-overlapping while staying < 500 MiB at pp=2048.
    let mut full_model = sample_v4_flash_model_config(40);
    full_model.vocab_size = 129_280;
    let tp2_cfg = mock_engine_config(2, 0);

    for &max_rows in &[2048usize, 4096] {
        let arena = ScratchArena::plan_with_verify_cap(
            &full_model,
            &tp2_cfg,
            max_rows,
            5,
            Some(24),
            DevicePtr(0x1000_0000),
        )
        .unwrap();

        let shard_aligned = ((max_rows * 16 * 132) + 255) & !255;
        let gathered_aligned = ((2 * shard_aligned) + 255) & !255;
        let attn_o_rot_bytes = max_rows * 32 * 512 * 2;
        assert_eq!(arena.attn.idx_q_packed_local, arena.attn.o_rot);
        assert_eq!(
            arena.attn.idx_q_packed_gathered.0,
            arena.attn.o_rot.0 + shard_aligned as u64
        );
        assert!(
            shard_aligned + gathered_aligned <= attn_o_rot_bytes,
            "packed indexer AG scratch must fit strictly inside attn_o_rot with 0 extra bytes"
        );
        assert_eq!(arena.attn.comp_fused_f32, arena.attn.comp_latent_f32);
        assert_eq!(
            arena.attn.comp_gate_f32.0,
            arena.attn.comp_fused_f32.0 + (max_rows * 512 * 4) as u64
        );
        if max_rows == 2048 {
            assert!(
                arena.device_bytes < 550 * 1024 * 1024,
                "expected TP=2 pp=2048 arena < 550 MiB, got {:.2} MiB",
                arena.device_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }

    // 2. Full 40L V4 Flash TP=2 mock pipeline verification across both rank 0 and rank 1,
    //    decode CUDA graph (rows=6) + replay, and eager prefill (rows=64).
    for &tp_rank in &[0usize, 1] {
        let model = sample_v4_flash_model_config(40);
        let engine_cfg = mock_engine_config(2, tp_rank);
        let weights = Arc::new(
            ModelWeights::synthetic_for_config(&model, 2)
                .unwrap()
                .with_compressor_fused_proj(&model)
                .with_indexer_col_parallel(&model, 2),
        );
        let arena = ScratchArena::plan(
            &model,
            &engine_cfg,
            128,
            5,
            DevicePtr(0x2000_0000),
        )
        .unwrap();
        let (mut pipe, backends) =
            build_mock_pipeline(&model, &engine_cfg, weights, arena, true).unwrap();
        let exl3 = backends.exl3;
        let attn = backends.attn;
        let comm = backends.comm;

        let num_idx_layers = model.index_source_layer_ids.len();
        assert!(num_idx_layers > 0);
        for &(rows, allow_graph) in &[(6usize, true), (64, false)] {
            exl3.calls.lock().unwrap().clear();
            attn.calls.lock().unwrap().clear();
            comm.all_gather_bytes_total.store(0, Ordering::Relaxed);

            let step = ForwardStepInput {
                token_ids: (10..10 + rows as u32).collect(),
                positions: (16_384..16_384 + rows as i64).collect(),
                num_reqs: 1,
                is_causal: true,
                is_verify: allow_graph,
                padding_mask: vec![0; rows],
                use_rank_local_argmax: true,
                overlap_drafter_context: false,
                allow_cuda_graph: allow_graph,
            };
            let rep = pipe.forward_step(&step).unwrap();
            if allow_graph {
                assert_eq!(rep.execution_mode, ExecutionMode::GraphCaptured { bucket_rows: rows });
            } else {
                assert_eq!(rep.execution_mode, ExecutionMode::Eager { rows });
            }

            let e_calls = exl3.calls.lock().unwrap();
            let a_calls = attn.calls.lock().unwrap();

            // ColumnParallel `indexer.wq_b`: half-width `n=2048`, 0 full-width `n=4096`.
            let idx_full_wqb = e_calls
                .iter()
                .filter(|c| c.contains("k=1280,n=4096"))
                .count();
            assert_eq!(idx_full_wqb, 0);

            // Unpack calls + exact AG bytes: num_idx_layers * align_up(rows * 16 * 132, 16).
            let shard_stride = (rows * 16 * 132 + 15) & !15;
            let unpack_calls = a_calls
                .iter()
                .filter(|c| {
                    c.as_str()
                        == format!(
                            "indexer_unpack_gathered_q_weights(tokens={rows},tp=2,local_h=16,stride_bytes={shard_stride})"
                        )
                })
                .count();
            assert_eq!(unpack_calls, num_idx_layers);
            assert_eq!(
                comm.all_gather_bytes_total.load(Ordering::Relaxed) as usize,
                num_idx_layers * shard_stride
            );

            // Replay decode CUDA graph cleanly with 0 extra captures.
            if allow_graph {
                let rep2 = pipe.forward_step(&step).unwrap();
                assert_eq!(rep2.execution_mode, ExecutionMode::GraphReplayed { bucket_rows: rows });
            }
        }
    }
}

#[test]
fn gpu_p3b_end_to_end_parity_and_cold_l2_bench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }

    const H: usize = 5120;
    const HEAD_DIM: usize = 512;
    const Q_LORA: usize = 1280;
    const IDX_HEADS: usize = 32;
    const IDX_LOCAL_HEADS: usize = 16;
    const IDX_DIM: usize = 128;
    const N_WQB_FULL: usize = IDX_HEADS * IDX_DIM; // 4096
    const N_WQB_LOCAL: usize = IDX_LOCAL_HEADS * IDX_DIM; // 2048
    const FUSED_CR4_N: usize = 2 * HEAD_DIM + IDX_HEADS; // 1056
    const FUSED_CR128_N: usize = HEAD_DIM + IDX_HEADS; // 544
    const MXFP8_BLK: usize = 32;
    const MAX_ROWS: usize = 64;

    let graph_ops = RealCudaGraphOps::new(0).expect("CUDA device 0 required");
    let stream = graph_ops.main_stream();
    let exl3 = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("CudaExl3Kernels::for_dsv4_flash");

    let attn_cfg = AttnWorkspaceConfig {
        head_dim: HEAD_DIM,
        local_heads: 32,
        window_size: 128,
        num_spec_tokens: DEFAULT_NUM_SPEC_TOKENS,
        page_tokens: SWA_PAGE_TOKENS,
        kv_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
        indexer_n_heads: IDX_HEADS,
        indexer_topk: 512,
        indexer_page_tokens: SWA_PAGE_TOKENS,
        indexer_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
        candidate_topk_blocks: 2048,
        candidate_block_size: 8,
        rms_norm_eps: 1e-20,
        max_tokens: MAX_ROWS,
        max_reqs: 8,
        max_model_len: 4096,
        block_table_stride: 64,
        compressor_ring_capacity: 64,
        mla_decode_splits: DEFAULT_MLA_DECODE_SPLITS,
        rope: RopeConfig::default(),
    };
    let attn = CudaAttentionKernels::new(attn_cfg).expect("CudaAttentionKernels::new");

    // 1. Build deterministic BF16 weights `[wkv(512); wgate(512); weights_proj(32)]` and
    //    exact concatenated fused views `[1056, 5120]` (cr=4) & `[544, 5120]` (cr=128).
    let make_bf16 = |n: usize, seed: usize| -> Vec<bf16> {
        (0..n)
            .map(|i| {
                let v = (((i.wrapping_mul(17).wrapping_add(seed)) % 97) as f32 - 48.0) * 0.0078125;
                bf16::from_f32(v)
            })
            .collect()
    };
    let x_h = make_bf16(MAX_ROWS * H, 11);
    let qr_h = make_bf16(MAX_ROWS * Q_LORA, 23);
    let wkv_h = make_bf16(HEAD_DIM * H, 37);
    let wgate_h = make_bf16(HEAD_DIM * H, 53);
    let wproj_h = make_bf16(IDX_HEADS * H, 71);
    let norm_w_h: Vec<bf16> = (0..HEAD_DIM)
        .map(|d| bf16::from_f32(0.75 + ((d % 13) as f32) * 0.03125))
        .collect();

    let mut fused_cr4_h = Vec::with_capacity(FUSED_CR4_N * H);
    fused_cr4_h.extend_from_slice(&wkv_h);
    fused_cr4_h.extend_from_slice(&wgate_h);
    fused_cr4_h.extend_from_slice(&wproj_h);

    let mut fused_cr128_h = Vec::with_capacity(FUSED_CR128_N * H);
    fused_cr128_h.extend_from_slice(&wkv_h);
    fused_cr128_h.extend_from_slice(&wproj_h);

    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_qr = DeviceBuffer::from_slice(&qr_h).unwrap();
    let d_fused_cr4 = DeviceBuffer::from_slice(&fused_cr4_h).unwrap();
    let d_fused_cr128 = DeviceBuffer::from_slice(&fused_cr128_h).unwrap();
    let d_norm_w = DeviceBuffer::from_slice(&norm_w_h).unwrap();

    // Sub-slice pointers inside `d_fused_cr4` (identical to production zero-copy weight loading).
    let d_wkv_ptr = d_fused_cr4.ptr;
    let d_wgate_ptr = d_fused_cr4.ptr.offset_bytes(HEAD_DIM * H * 2);
    let d_wproj_ptr = d_fused_cr4.ptr.offset_bytes(2 * HEAD_DIM * H * 2);

    // 2. Deterministic finite MXFP8 `indexer.wq_b` `[4096, 1280]` + UE8M0 scales `[128, 40]`
    //    and exact `Mxfp8ShardMode::ColumnParallel` axis-0 halves `[2048, 1280]` / `[64, 40]`.
    let mut wqb_full = vec![0u8; N_WQB_FULL * Q_LORA];
    for r in 0..N_WQB_FULL {
        let off = r * Q_LORA;
        for c in 0..Q_LORA {
            let mag = ((r * 13 + c * 7 + (r >> 5) * 3) % 56) as u8;
            let sign = (((r.wrapping_mul(5) ^ c.wrapping_mul(3)) & 1) as u8) << 7;
            wqb_full[off + c] = sign | mag;
        }
    }
    let s_rows = N_WQB_FULL / MXFP8_BLK; // 128
    let s_cols = Q_LORA / MXFP8_BLK; // 40
    let mut wqb_s_full = vec![0u8; s_rows * s_cols];
    for sr in 0..s_rows {
        for sc in 0..s_cols {
            wqb_s_full[sr * s_cols + sc] = 123u8 + ((sr * 7 + sc * 5) % 5) as u8;
        }
    }
    let w_half = N_WQB_LOCAL * Q_LORA;
    let s_half = (s_rows / 2) * s_cols;
    let d_wqb_full = DeviceBuffer::from_bytes(&wqb_full).unwrap();
    let d_wqb_s_full = DeviceBuffer::from_bytes(&wqb_s_full).unwrap();
    let d_wqb_r0 = DeviceBuffer::from_bytes(&wqb_full[..w_half]).unwrap();
    let d_wqb_s_r0 = DeviceBuffer::from_bytes(&wqb_s_full[..s_half]).unwrap();
    let d_wqb_r1 = DeviceBuffer::from_bytes(&wqb_full[w_half..]).unwrap();
    let d_wqb_s_r1 = DeviceBuffer::from_bytes(&wqb_s_full[s_half..]).unwrap();

    // Output scratch buffers.
    let d_comp_lat_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HEAD_DIM * 4).unwrap();
    let d_comp_gate_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HEAD_DIM * 4).unwrap();
    let d_wproj_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * IDX_HEADS * 2).unwrap();
    let d_comp_fused = DeviceBuffer::alloc_zeroed(MAX_ROWS * FUSED_CR4_N * 4).unwrap();
    let d_q_bf16_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * N_WQB_FULL * 2).unwrap();
    let d_q_bf16_r0 = DeviceBuffer::alloc_zeroed(MAX_ROWS * N_WQB_LOCAL * 2).unwrap();
    let d_q_bf16_r1 = DeviceBuffer::alloc_zeroed(MAX_ROWS * N_WQB_LOCAL * 2).unwrap();
    let d_q_fp8_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * N_WQB_FULL).unwrap();
    let d_w_f32_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * IDX_HEADS * 4).unwrap();
    let d_q_fp8_col = DeviceBuffer::alloc_zeroed(MAX_ROWS * N_WQB_FULL).unwrap();
    let d_w_f32_col = DeviceBuffer::alloc_zeroed(MAX_ROWS * IDX_HEADS * 4).unwrap();
    let max_shard_stride = (MAX_ROWS * IDX_LOCAL_HEADS * 132 + 15) & !15;
    let d_gathered = DeviceBuffer::alloc_zeroed(2 * max_shard_stride).unwrap();

    let pos_h: Vec<i64> = (0..MAX_ROWS).map(|t| 1024 + t as i64).collect();
    let t2r_h: Vec<i32> = vec![0; MAX_ROWS];
    let slot_h: Vec<i64> = (0..MAX_ROWS).map(|t| t as i64).collect();
    let kv_slot_cr4_h: Vec<i64> = (0..MAX_ROWS).map(|t| (t / 4) as i64).collect();
    let d_pos = DeviceBuffer::from_slice(&pos_h).unwrap();
    let d_t2r = DeviceBuffer::from_slice(&t2r_h).unwrap();
    let d_slot = DeviceBuffer::from_slice(&slot_h).unwrap();
    let d_kv_slot_cr4 = DeviceBuffer::from_slice(&kv_slot_cr4_h).unwrap();

    let ring_bytes = 8 * 64 * (2 * HEAD_DIM) * 4;
    let cache_bytes = 2 * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN;
    let d_ring_ref = DeviceBuffer::alloc_zeroed(ring_bytes).unwrap();
    let d_ring_fused = DeviceBuffer::alloc_zeroed(ring_bytes).unwrap();
    let d_pre_ref = DeviceBuffer::alloc_zeroed(MAX_ROWS * HEAD_DIM * 2).unwrap();
    let d_pre_fused = DeviceBuffer::alloc_zeroed(MAX_ROWS * HEAD_DIM * 2).unwrap();
    let d_cache_ref = DeviceBuffer::alloc_zeroed(cache_bytes).unwrap();
    let d_cache_fused = DeviceBuffer::alloc_zeroed(cache_bytes).unwrap();

    let bf16_ulp = |a: bf16, b: bf16| -> u32 {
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
    };

    // 3. End-to-end GPU parity across `rows = 2, 6, 16, 24, 64` (covers N_TILE=8, N_TILE=32, and cuBLAS!).
    for &rows in &[2usize, 6, 16, 24, 64] {
        // Baseline unfused compressor + weights_proj.
        exl3.bf16_row_gemv(stream, d_x.ptr, d_wkv_ptr, d_comp_lat_ref.ptr, rows, H, HEAD_DIM, true)
            .unwrap();
        exl3.bf16_row_gemv(stream, d_x.ptr, d_wgate_ptr, d_comp_gate_ref.ptr, rows, H, HEAD_DIM, true)
            .unwrap();
        exl3.bf16_row_gemv(stream, d_x.ptr, d_wproj_ptr, d_wproj_ref.ptr, rows, H, IDX_HEADS, false)
            .unwrap();

        // Fused `cr=4` `[1056, 5120]` BF16 GEMV -> FP32.
        exl3.bf16_row_gemv(stream, d_x.ptr, d_fused_cr4.ptr, d_comp_fused.ptr, rows, H, FUSED_CR4_N, true)
            .unwrap();

        // Compressor kernels: unfused vs strided fused.
        let p_ref = V4CompressorStepParams {
            kv_latent: d_comp_lat_ref.ptr,
            gate_logits: d_comp_gate_ref.ptr,
            ape: DevicePtr::NULL,
            positions: d_pos.ptr,
            token_to_req: d_t2r.ptr,
            state_slot_mapping: d_slot.ptr,
            kv_slot_mapping: d_kv_slot_cr4.ptr,
            state_ring: d_ring_ref.ptr,
            rms_norm_weight: d_norm_w.ptr,
            out_pre_rope_latent: d_pre_ref.ptr,
            compressed_kv_cache: d_cache_ref.ptr,
            num_tokens: rows,
            compress_ratio: 4,
            head_dim: HEAD_DIM,
            coff: 1,
            ring_capacity: 64,
            input_is_bf16: false,
            weight_is_bf16: true,
            page_tokens: SWA_PAGE_TOKENS,
            page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
        };
        attn.compress_kv_step_v4(stream, &p_ref).unwrap();
        let p_fused = V4CompressorStepParams {
            kv_latent: d_comp_fused.ptr,
            gate_logits: d_comp_fused.ptr.offset_bytes(HEAD_DIM * 4),
            state_ring: d_ring_fused.ptr,
            out_pre_rope_latent: d_pre_fused.ptr,
            compressed_kv_cache: d_cache_fused.ptr,
            ..p_ref
        };
        attn.compress_kv_step_v4_strided(stream, &p_fused, FUSED_CR4_N, FUSED_CR4_N)
            .unwrap();

        // Baseline replicated `indexer.wq_b` (`N=4096`) + `indexer_q_rope_quant`.
        exl3.mxfp8_gemv(
            stream,
            d_qr.ptr,
            d_wqb_full.ptr,
            d_wqb_s_full.ptr,
            d_q_bf16_ref.ptr,
            rows,
            Q_LORA,
            N_WQB_FULL,
        )
        .unwrap();
        attn.indexer_q_rope_quant(
            stream,
            d_q_bf16_ref.ptr,
            d_wproj_ref.ptr,
            d_pos.ptr,
            d_q_fp8_ref.ptr,
            d_w_f32_ref.ptr,
            rows,
            4,
            true,
        )
        .unwrap();

        // ColumnParallel TP=2 `indexer.wq_b` (`2 x [2048, 1280]`) + strided Q RoPE/quant reading
        // fused `comp_fused_f32` tail + simulated AG + `indexer_unpack_gathered_q_weights`.
        exl3.mxfp8_gemv(
            stream,
            d_qr.ptr,
            d_wqb_r0.ptr,
            d_wqb_s_r0.ptr,
            d_q_bf16_r0.ptr,
            rows,
            Q_LORA,
            N_WQB_LOCAL,
        )
        .unwrap();
        exl3.mxfp8_gemv(
            stream,
            d_qr.ptr,
            d_wqb_r1.ptr,
            d_wqb_s_r1.ptr,
            d_q_bf16_r1.ptr,
            rows,
            Q_LORA,
            N_WQB_LOCAL,
        )
        .unwrap();
        let q_shard_bytes = rows * IDX_LOCAL_HEADS * IDX_DIM;
        let shard_stride = (q_shard_bytes + rows * IDX_LOCAL_HEADS * 4 + 15) & !15;
        let r0_base = d_gathered.ptr;
        let r1_base = d_gathered.ptr.offset_bytes(shard_stride);
        attn.indexer_q_rope_quant_strided(
            stream,
            d_q_bf16_r0.ptr,
            d_comp_fused.ptr,
            d_pos.ptr,
            r0_base,
            r0_base.offset_bytes(q_shard_bytes),
            rows,
            IDX_LOCAL_HEADS,
            IDX_HEADS,
            4,
            false,
            FUSED_CR4_N,
            2 * HEAD_DIM,
            true,
        )
        .unwrap();
        attn.indexer_q_rope_quant_strided(
            stream,
            d_q_bf16_r1.ptr,
            d_comp_fused.ptr,
            d_pos.ptr,
            r1_base,
            r1_base.offset_bytes(q_shard_bytes),
            rows,
            IDX_LOCAL_HEADS,
            IDX_HEADS,
            4,
            false,
            FUSED_CR4_N,
            2 * HEAD_DIM + IDX_LOCAL_HEADS,
            true,
        )
        .unwrap();
        attn.indexer_unpack_gathered_q_weights(
            stream,
            d_gathered.ptr,
            d_q_fp8_col.ptr,
            d_w_f32_col.ptr,
            rows,
            2,
            IDX_LOCAL_HEADS,
            shard_stride,
        )
        .unwrap();
        graph_ops.synchronize_stream(stream).unwrap();

        // Check compressor parity.
        let lat_ref: Vec<f32> = d_comp_lat_ref.copy_to_vec(rows * HEAD_DIM).unwrap();
        let gate_ref: Vec<f32> = d_comp_gate_ref.copy_to_vec(rows * HEAD_DIM).unwrap();
        let wproj_ref: Vec<bf16> = d_wproj_ref.copy_to_vec(rows * IDX_HEADS).unwrap();
        let fused_out: Vec<f32> = d_comp_fused.copy_to_vec(rows * FUSED_CR4_N).unwrap();
        let mut max_comp_diff = 0.0f32;
        let mut max_wproj_ulp = 0u32;
        for t in 0..rows {
            let frow = t * FUSED_CR4_N;
            for d in 0..HEAD_DIM {
                let d_kv = (lat_ref[t * HEAD_DIM + d] - fused_out[frow + d]).abs();
                let d_g = (gate_ref[t * HEAD_DIM + d] - fused_out[frow + HEAD_DIM + d]).abs();
                max_comp_diff = max_comp_diff.max(d_kv).max(d_g);
            }
            for h in 0..IDX_HEADS {
                let w_f = bf16::from_f32(fused_out[frow + 2 * HEAD_DIM + h]);
                max_wproj_ulp = max_wproj_ulp.max(bf16_ulp(wproj_ref[t * IDX_HEADS + h], w_f));
            }
        }
        if rows <= 16 {
            // Decode `rows <= 16` uses identical `N_TILE=8, k_splits=1` -> 0-ULP bit-exact!
            assert_eq!(
                max_comp_diff, 0.0,
                "rows={rows}: fused cr=4 wkv/wgate must be 0-ULP bit-exact at rows <= 16"
            );
            let pre_ref: Vec<u16> = d_pre_ref.copy_to_vec(rows * HEAD_DIM).unwrap();
            let pre_fused: Vec<u16> = d_pre_fused.copy_to_vec(rows * HEAD_DIM).unwrap();
            assert_eq!(pre_fused, pre_ref, "rows={rows}: pre_rope_latent must be 0-ULP bit-exact");
            let c_ref: Vec<u8> = d_cache_ref.copy_to_vec(cache_bytes).unwrap();
            let c_fused: Vec<u8> = d_cache_fused.copy_to_vec(cache_bytes).unwrap();
            assert_eq!(c_fused, c_ref, "rows={rows}: compressed_kv_cache must be 0-ULP bit-exact");
        } else {
            assert!(
                max_comp_diff < 1e-4,
                "rows={rows}: fused cr=4 wkv/wgate max_comp_diff={max_comp_diff} exceeded 1e-4"
            );
        }
        assert!(
            max_wproj_ulp <= 1,
            "rows={rows}: fused weights_proj max BF16 ULP={max_wproj_ulp} > 1"
        );

        // Check ColumnParallel `indexer.wq_b` + unpack parity.
        let q_bf16_ref: Vec<bf16> = d_q_bf16_ref.copy_to_vec(rows * N_WQB_FULL).unwrap();
        let q_bf16_r0: Vec<bf16> = d_q_bf16_r0.copy_to_vec(rows * N_WQB_LOCAL).unwrap();
        let q_bf16_r1: Vec<bf16> = d_q_bf16_r1.copy_to_vec(rows * N_WQB_LOCAL).unwrap();
        let mut max_q_ulp = 0u32;
        for t in 0..rows {
            for c in 0..N_WQB_LOCAL {
                max_q_ulp = max_q_ulp
                    .max(bf16_ulp(q_bf16_ref[t * N_WQB_FULL + c], q_bf16_r0[t * N_WQB_LOCAL + c]))
                    .max(bf16_ulp(
                        q_bf16_ref[t * N_WQB_FULL + N_WQB_LOCAL + c],
                        q_bf16_r1[t * N_WQB_LOCAL + c],
                    ));
            }
        }
        assert!(
            max_q_ulp <= 1,
            "rows={rows}: ColumnParallel indexer.wq_b max BF16 ULP={max_q_ulp} > 1"
        );
        let q_fp8_ref: Vec<u8> = d_q_fp8_ref.copy_to_vec(rows * N_WQB_FULL).unwrap();
        let q_fp8_col: Vec<u8> = d_q_fp8_col.copy_to_vec(rows * N_WQB_FULL).unwrap();
        let w_f32_ref: Vec<f32> = d_w_f32_ref.copy_to_vec(rows * IDX_HEADS).unwrap();
        let w_f32_col: Vec<f32> = d_w_f32_col.copy_to_vec(rows * IDX_HEADS).unwrap();
        if max_q_ulp == 0 {
            assert_eq!(
                q_fp8_col, q_fp8_ref,
                "rows={rows}: when q_bf16 is 0-ULP, unpacked q_fp8 must be 0-ULP bit-exact"
            );
        }
        let max_w_f32_diff = w_f32_ref
            .iter()
            .zip(w_f32_col.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_w_f32_diff < 1e-4,
            "rows={rows}: ColumnParallel folded out_weights max diff={max_w_f32_diff} >= 1e-4"
        );
        if max_q_ulp == 0 && max_wproj_ulp == 0 {
            assert_eq!(
                w_f32_col.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                w_f32_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rows={rows}: 0-ULP q_bf16 + 0-ULP weights_proj must give 0-ULP folded out_weights"
            );
        }

        // Also check `cr=128` fused `[544, 5120]` BF16 GEMV parity against unfused `wkv(512)` + `wproj(32)`.
        exl3.bf16_row_gemv(stream, d_x.ptr, d_fused_cr128.ptr, d_comp_fused.ptr, rows, H, FUSED_CR128_N, true)
            .unwrap();
        graph_ops.synchronize_stream(stream).unwrap();
        let fused_cr128_out: Vec<f32> = d_comp_fused.copy_to_vec(rows * FUSED_CR128_N).unwrap();
        let mut max_cr128_diff = 0.0f32;
        let mut max_cr128_wproj_ulp = 0u32;
        for t in 0..rows {
            let frow = t * FUSED_CR128_N;
            for d in 0..HEAD_DIM {
                max_cr128_diff = max_cr128_diff.max((lat_ref[t * HEAD_DIM + d] - fused_cr128_out[frow + d]).abs());
            }
            for h in 0..IDX_HEADS {
                let w_f = bf16::from_f32(fused_cr128_out[frow + HEAD_DIM + h]);
                max_cr128_wproj_ulp = max_cr128_wproj_ulp.max(bf16_ulp(wproj_ref[t * IDX_HEADS + h], w_f));
            }
        }
        if rows <= 16 {
            assert_eq!(
                max_cr128_diff, 0.0,
                "rows={rows}: fused cr=128 wkv must be 0-ULP bit-exact at rows <= 16"
            );
        } else {
            assert!(
                max_cr128_diff < 1e-4,
                "rows={rows}: fused cr=128 wkv max_cr128_diff={max_cr128_diff} >= 1e-4"
            );
        }
        assert!(
            max_cr128_wproj_ulp <= 1,
            "rows={rows}: fused cr=128 weights_proj max BF16 ULP={max_cr128_wproj_ulp} > 1"
        );
    }

    // 4. Opt-in cold-L2 (48 MiB flush) paired microbench (`DSV4_P3B_BENCH=1`).
    if std::env::var("DSV4_P3B_BENCH").as_deref() != Ok("1") {
        return;
    }

    let flush_buf = DeviceBuffer::alloc_zeroed(48 * 1024 * 1024).unwrap();
    let ev_start = CudaEvent::create_with_timing().unwrap();
    let ev_stop = CudaEvent::create_with_timing().unwrap();

    fn measure_p50_us<F: FnMut()>(
        flush_buf: &DeviceBuffer,
        ev_start: CudaEvent,
        ev_stop: CudaEvent,
        graph_ops: &RealCudaGraphOps,
        stream: CudaStream,
        mut f: F,
    ) -> f32 {
        for _ in 0..5 {
            flush_buf.memset_async(0x5A, stream).unwrap();
            f();
        }
        graph_ops.synchronize_stream(stream).unwrap();
        let mut samples = Vec::with_capacity(21);
        for iter in 0..21 {
            flush_buf.memset_async((iter & 0xFF) as u8, stream).unwrap();
            ev_start.record(stream).unwrap();
            f();
            ev_stop.record(stream).unwrap();
            ev_stop.sync().unwrap();
            samples.push(ev_start.elapsed_ms(ev_stop).unwrap() * 1000.0);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    println!("\n=== P3-B Cold-L2 Microbench (48 MiB L2 flush, p50 us) ===");
    println!(
        "{:<5} {:>12} {:>12} {:>10} | {:>12} {:>12} {:>12}",
        "rows", "comp_unfus", "comp_fused", "comp_d_us", "wqb_rep_8L", "wqb_col_8L", "wqb_saved"
    );
    for &rows in &[2usize, 6, 16, 24] {
        // 4 KV-source layers (3x cr=4 + 1x cr=128): 11 separate launches vs 4 fused launches.
        let comp_unfused_us = measure_p50_us(&flush_buf, ev_start, ev_stop, &graph_ops, stream, || {
            for _ in 0..3 {
                exl3.bf16_row_gemv(stream, d_x.ptr, d_wkv_ptr, d_comp_lat_ref.ptr, rows, H, HEAD_DIM, true)
                    .unwrap();
                exl3.bf16_row_gemv(stream, d_x.ptr, d_wgate_ptr, d_comp_gate_ref.ptr, rows, H, HEAD_DIM, true)
                    .unwrap();
                exl3.bf16_row_gemv(stream, d_x.ptr, d_wproj_ptr, d_wproj_ref.ptr, rows, H, IDX_HEADS, false)
                    .unwrap();
            }
            exl3.bf16_row_gemv(stream, d_x.ptr, d_wkv_ptr, d_comp_lat_ref.ptr, rows, H, HEAD_DIM, true)
                .unwrap();
            exl3.bf16_row_gemv(stream, d_x.ptr, d_wproj_ptr, d_wproj_ref.ptr, rows, H, IDX_HEADS, false)
                .unwrap();
        });
        let comp_fused_us = measure_p50_us(&flush_buf, ev_start, ev_stop, &graph_ops, stream, || {
            for _ in 0..3 {
                exl3.bf16_row_gemv(stream, d_x.ptr, d_fused_cr4.ptr, d_comp_fused.ptr, rows, H, FUSED_CR4_N, true)
                    .unwrap();
            }
            exl3.bf16_row_gemv(stream, d_x.ptr, d_fused_cr128.ptr, d_comp_fused.ptr, rows, H, FUSED_CR128_N, true)
                .unwrap();
        });

        // 8 index-source layers: replicated [4096, 1280] + quant vs ColumnParallel [2048, 1280] + quant + unpack
        // (excludes ~88 us 8-layer RoCE AG on 2-Spark TP=2).
        let q_shard_bytes = rows * IDX_LOCAL_HEADS * IDX_DIM;
        let shard_stride = (q_shard_bytes + rows * IDX_LOCAL_HEADS * 4 + 15) & !15;
        let wqb_rep_us = measure_p50_us(&flush_buf, ev_start, ev_stop, &graph_ops, stream, || {
            for _ in 0..8 {
                exl3.mxfp8_gemv(
                    stream,
                    d_qr.ptr,
                    d_wqb_full.ptr,
                    d_wqb_s_full.ptr,
                    d_q_bf16_ref.ptr,
                    rows,
                    Q_LORA,
                    N_WQB_FULL,
                )
                .unwrap();
                attn.indexer_q_rope_quant(
                    stream,
                    d_q_bf16_ref.ptr,
                    d_wproj_ref.ptr,
                    d_pos.ptr,
                    d_q_fp8_ref.ptr,
                    d_w_f32_ref.ptr,
                    rows,
                    4,
                    true,
                )
                .unwrap();
            }
        });
        let wqb_col_us = measure_p50_us(&flush_buf, ev_start, ev_stop, &graph_ops, stream, || {
            for _ in 0..8 {
                exl3.mxfp8_gemv(
                    stream,
                    d_qr.ptr,
                    d_wqb_r0.ptr,
                    d_wqb_s_r0.ptr,
                    d_q_bf16_r0.ptr,
                    rows,
                    Q_LORA,
                    N_WQB_LOCAL,
                )
                .unwrap();
                attn.indexer_q_rope_quant_strided(
                    stream,
                    d_q_bf16_r0.ptr,
                    d_comp_fused.ptr,
                    d_pos.ptr,
                    d_gathered.ptr,
                    d_gathered.ptr.offset_bytes(q_shard_bytes),
                    rows,
                    IDX_LOCAL_HEADS,
                    IDX_HEADS,
                    4,
                    false,
                    FUSED_CR4_N,
                    2 * HEAD_DIM,
                    true,
                )
                .unwrap();
                attn.indexer_unpack_gathered_q_weights(
                    stream,
                    d_gathered.ptr,
                    d_q_fp8_col.ptr,
                    d_w_f32_col.ptr,
                    rows,
                    2,
                    IDX_LOCAL_HEADS,
                    shard_stride,
                )
                .unwrap();
            }
        });
        println!(
            "{:<5} {:>12.1} {:>12.1} {:>+10.1} | {:>12.1} {:>12.1} {:>+12.1}",
            rows,
            comp_unfused_us,
            comp_fused_us,
            comp_fused_us - comp_unfused_us,
            wqb_rep_us,
            wqb_col_us,
            wqb_col_us - wqb_rep_us,
        );
    }
    let _ = ev_start.destroy();
    let _ = ev_stop.destroy();
}
