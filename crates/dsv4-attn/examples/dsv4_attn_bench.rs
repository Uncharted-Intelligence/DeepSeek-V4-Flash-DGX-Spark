// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Real-geometry DeepSeek V4 Flash TP2 Attention Microbenchmark (`dsv4-attn`).
//!
//! Measures CUDA-graph-timed cold-DRAM p50 microseconds on GB10 (`sm_121a`) across
//! `rows in [1, 6, 12, 24]` and `ctx_len in [2048, 8192, 35000, 128000]` for every
//! V4 Flash attention op and projects total 40-layer attention ms/step.

use dsv4_attn::{
    AttnWorkspaceConfig, AttentionKernels, CudaAttentionKernels, IndexerStepParams, RopeConfig,
    SparseMlaParams, SwaGroupTarget, V4CompressorStepParams, DEFAULT_COMPRESSOR_RING_CAP,
    DEFAULT_MLA_DECODE_SPLITS, DEFAULT_NUM_SPEC_TOKENS,
};
use dsv4_core::{DevicePtr, INDEXER_K_BYTES_PER_ROW, SWA_KV_BYTES_PER_TOKEN, SWA_PAGE_TOKENS};
use dsv4_cuda::CudaStream;
use half::bf16;
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr};

const LOCAL_HEADS: usize = 32; // 64 / TP2
const HEAD_DIM: usize = 512;
const WINDOW_SIZE: usize = 128;
const INDEXER_HEADS: usize = 32;
const INDEXER_DIM: usize = 128;
const INDEXER_TOPK: usize = 512;
const CAND_TOPK_BLOCKS: usize = 2048;
const CAND_BLOCK_SIZE: usize = 8;
const LOCAL_GROUPS: usize = 4; // 8 / TP2
const HEADS_PER_GROUP: usize = 8;
const MAX_CTX: usize = 128_000;
const L2_FLUSH_BYTES: usize = 48 * 1024 * 1024; // > GB10 24 MiB L2

const BENCH_ROWS: [usize; 4] = [1, 6, 12, 24];
const BENCH_CTXS: [usize; 4] = [2048, 8192, 35_000, 128_000];

extern "C" {
    fn dsv4_attn_device_malloc_zero(bytes: usize, out_dev: *mut u64) -> c_int;
    fn dsv4_attn_device_free(dev: u64) -> c_int;
    fn dsv4_attn_memcpy_h2d(dst: u64, src: *const c_void, bytes: usize) -> c_int;
    fn dsv4_attn_memset_async(dst: u64, value: c_int, bytes: usize, stream_raw: u64) -> c_int;
    fn dsv4_attn_stream_create(out_stream: *mut u64) -> c_int;
    fn dsv4_attn_stream_destroy(stream_raw: u64) -> c_int;
    fn dsv4_attn_stream_sync(stream_raw: u64) -> c_int;
    fn dsv4_attn_stream_begin_capture(stream_raw: u64) -> c_int;
    fn dsv4_attn_stream_end_capture_instantiate(stream_raw: u64, out_exec: *mut u64) -> c_int;
    fn dsv4_attn_graph_launch(exec_raw: u64, stream_raw: u64) -> c_int;
    fn dsv4_attn_graph_destroy(exec_raw: u64) -> c_int;
    fn dsv4_attn_event_create_timed(out_event: *mut u64) -> c_int;
    fn dsv4_attn_event_destroy(event_raw: u64) -> c_int;
    fn dsv4_attn_event_record(event_raw: u64, stream_raw: u64) -> c_int;
    fn dsv4_attn_event_sync(event_raw: u64) -> c_int;
    fn dsv4_attn_event_elapsed_ms(start_raw: u64, stop_raw: u64, out_ms: *mut f32) -> c_int;
    fn dsv4_attn_cuda_err_str(code: c_int) -> *const c_char;
}

fn cuda_ok(code: c_int, op: &str) {
    if code != 0 {
        let msg = unsafe {
            let p = dsv4_attn_cuda_err_str(code);
            if p.is_null() {
                "unknown CUDA error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        panic!("CUDA error in {op} (code={code}): {msg}");
    }
}

struct DevBuf {
    ptr: DevicePtr,
    bytes: usize,
}

impl DevBuf {
    fn new(bytes: usize) -> Self {
        let mut raw = 0u64;
        cuda_ok(
            unsafe { dsv4_attn_device_malloc_zero(bytes.max(16), &mut raw) },
            "cudaMalloc",
        );
        Self {
            ptr: DevicePtr(raw),
            bytes,
        }
    }

    fn upload<T: Copy>(&self, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(n <= self.bytes);
        cuda_ok(
            unsafe { dsv4_attn_memcpy_h2d(self.ptr.0, data.as_ptr() as *const c_void, n) },
            "cudaMemcpyH2D",
        );
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_attn_device_free(self.ptr.0);
        }
    }
}

struct Stream(CudaStream);

impl Stream {
    fn new() -> Self {
        let mut raw = 0u64;
        cuda_ok(unsafe { dsv4_attn_stream_create(&mut raw) }, "stream_create");
        Self(CudaStream(raw))
    }

    fn sync(&self) {
        cuda_ok(unsafe { dsv4_attn_stream_sync(self.0 .0) }, "stream_sync");
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_attn_stream_destroy(self.0 .0);
        }
    }
}

struct TimedEvent(u64);

impl TimedEvent {
    fn new() -> Self {
        let mut raw = 0u64;
        cuda_ok(
            unsafe { dsv4_attn_event_create_timed(&mut raw) },
            "event_create",
        );
        Self(raw)
    }

    fn record(&self, s: &Stream) {
        cuda_ok(
            unsafe { dsv4_attn_event_record(self.0, s.0 .0) },
            "event_record",
        );
    }

    fn sync(&self) {
        cuda_ok(unsafe { dsv4_attn_event_sync(self.0) }, "event_sync");
    }

    fn elapsed_us(a: &Self, b: &Self) -> f64 {
        let mut ms = 0.0f32;
        cuda_ok(
            unsafe { dsv4_attn_event_elapsed_ms(a.0, b.0, &mut ms) },
            "event_elapsed",
        );
        (ms as f64) * 1000.0
    }
}

impl Drop for TimedEvent {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_attn_event_destroy(self.0);
        }
    }
}

struct GraphExec(u64);

impl GraphExec {
    fn capture(s: &Stream, body: impl FnOnce()) -> Self {
        cuda_ok(
            unsafe { dsv4_attn_stream_begin_capture(s.0 .0) },
            "begin_capture",
        );
        body();
        let mut exec = 0u64;
        cuda_ok(
            unsafe { dsv4_attn_stream_end_capture_instantiate(s.0 .0, &mut exec) },
            "end_capture",
        );
        Self(exec)
    }

    fn launch(&self, s: &Stream) {
        cuda_ok(unsafe { dsv4_attn_graph_launch(self.0, s.0 .0) }, "graph_launch");
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_attn_graph_destroy(self.0);
        }
    }
}

fn time_cold_graph_p50_us(
    stream: &Stream,
    l2_flush: &DevBuf,
    warmup: usize,
    iters: usize,
    capture_body: impl FnOnce(),
) -> f64 {
    let graph = GraphExec::capture(stream, capture_body);
    let ev_a = TimedEvent::new();
    let ev_b = TimedEvent::new();

    for i in 0..warmup {
        cuda_ok(
            unsafe { dsv4_attn_memset_async(l2_flush.ptr.0, (i & 0xff) as c_int, l2_flush.bytes, stream.0 .0) },
            "l2_flush_warmup",
        );
        graph.launch(stream);
    }
    stream.sync();

    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        cuda_ok(
            unsafe { dsv4_attn_memset_async(l2_flush.ptr.0, ((i + 1) & 0xff) as c_int, l2_flush.bytes, stream.0 .0) },
            "l2_flush",
        );
        ev_a.record(stream);
        graph.launch(stream);
        ev_b.record(stream);
        ev_b.sync();
        samples.push(TimedEvent::elapsed_us(&ev_a, &ev_b));
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn det_val(seed: usize) -> f32 {
    let mut x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    (u - 0.5) * 2.0
}

fn main() {
    let mut warmup = 5usize;
    let mut iters = 25usize;
    let mut mla_splits = 0usize; // 0 => auto SM121-optimal dynamic splits per (rows, has_cmp)
    let mut prefill_chunk: Option<usize> = None;
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--warmup" => {
                i += 1;
                warmup = args[i].parse().expect("invalid --warmup");
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse().expect("invalid --iters");
            }
            "--mla-splits" => {
                i += 1;
                mla_splits = args[i].parse().expect("invalid --mla-splits");
            }
            "--prefill" => {
                i += 1;
                prefill_chunk = Some(args[i].parse().expect("invalid --prefill"));
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    if let Some(chunk) = prefill_chunk {
        run_prefill_bench(chunk, warmup, iters);
        return;
    }

    let max_pages = (MAX_CTX + SWA_PAGE_TOKENS - 1) / SWA_PAGE_TOKENS;
    let bt_stride = max_pages;
    let cfg = AttnWorkspaceConfig {
        head_dim: HEAD_DIM,
        local_heads: LOCAL_HEADS,
        window_size: WINDOW_SIZE,
        num_spec_tokens: DEFAULT_NUM_SPEC_TOKENS,
        page_tokens: SWA_PAGE_TOKENS,
        kv_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
        indexer_n_heads: INDEXER_HEADS,
        indexer_topk: INDEXER_TOPK,
        indexer_page_tokens: SWA_PAGE_TOKENS,
        indexer_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
        candidate_topk_blocks: CAND_TOPK_BLOCKS,
        candidate_block_size: CAND_BLOCK_SIZE,
        rms_norm_eps: 1e-20,
        max_tokens: 32,
        max_reqs: 4,
        max_model_len: MAX_CTX,
        block_table_stride: bt_stride,
        compressor_ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
        mla_decode_splits: mla_splits.max(DEFAULT_MLA_DECODE_SPLITS),
        rope: RopeConfig::default(),
    };
    let kernels = CudaAttentionKernels::new(cfg.clone()).expect("CudaAttentionKernels::new");
    let stream = Stream::new();
    let l2_flush = DevBuf::new(L2_FLUSH_BYTES);

    // Pre-reserve dense + candidate-block indexer scratch for full 24 x 128K so graph capture never reallocs.
    kernels
        .reserve_indexer_scratch(24, MAX_CTX, 1)
        .expect("reserve_indexer_scratch");

    // Allocate real-scale 128K KV cache (67.6 MiB) + 128K FP8 indexer K-cache (16.9 MiB).
    let d_swa_cache = DevBuf::new(max_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
    let d_cmp_cache = DevBuf::new(max_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
    let d_idx_k_cache = DevBuf::new(max_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);

    // Populate representative non-zero bytes in caches so FP8/UE8M0/ReLU math is realistic (non-zero!).
    let mut one_kv_page = vec![0u8; SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN];
    for j in 0..SWA_PAGE_TOKENS * HEAD_DIM {
        one_kv_page[j] = ((j * 37 + 13) % 120) as u8;
    }
    for j in 0..SWA_PAGE_TOKENS * 16 {
        one_kv_page[SWA_PAGE_TOKENS * HEAD_DIM + j] = 124; // 2^-3 UE8M0
    }
    for p in 0..16 {
        cuda_ok(
            unsafe {
                dsv4_attn_memcpy_h2d(
                    d_swa_cache.ptr.0 + (p * one_kv_page.len()) as u64,
                    one_kv_page.as_ptr() as *const c_void,
                    one_kv_page.len(),
                )
            },
            "init swa page",
        );
    }
    let mut one_idx_page = vec![0u8; SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW];
    for j in 0..SWA_PAGE_TOKENS * INDEXER_DIM {
        one_idx_page[j] = ((j * 29 + 7) % 110) as u8;
    }
    for r in 0..SWA_PAGE_TOKENS {
        let s = (0.05f32).to_le_bytes();
        let off = SWA_PAGE_TOKENS * INDEXER_DIM + r * 4;
        one_idx_page[off..off + 4].copy_from_slice(&s);
    }
    for p in (0..max_pages).step_by(16) {
        cuda_ok(
            unsafe {
                dsv4_attn_memcpy_h2d(
                    d_idx_k_cache.ptr.0 + (p * one_idx_page.len()) as u64,
                    one_idx_page.as_ptr() as *const c_void,
                    one_idx_page.len(),
                )
            },
            "init idx page",
        );
    }

    let max_rows = 24usize;
    let d_q = DevBuf::new(max_rows * LOCAL_HEADS * HEAD_DIM * 2);
    let d_kv = DevBuf::new(max_rows * HEAD_DIM * 2);
    let d_kv_f32 = DevBuf::new(max_rows * HEAD_DIM * 4);
    let d_gate_f32 = DevBuf::new(max_rows * HEAD_DIM * 4);
    let d_rms = DevBuf::new(HEAD_DIM * 4);
    let d_pre_rope = DevBuf::new(max_rows * HEAD_DIM * 2);
    let d_pos = DevBuf::new(max_rows * 8);
    let d_slots = DevBuf::new(max_rows * 8);
    let d_cmp_slots = DevBuf::new(max_rows * 8);
    let d_cu = DevBuf::new(8 * 4);
    let d_seq = DevBuf::new(4 * 4);
    let d_bt = DevBuf::new(4 * bt_stride * 4);
    let d_idx_k_pre = DevBuf::new(max_rows * INDEXER_DIM * 2);
    let d_idx_k_norm = DevBuf::new(INDEXER_DIM * 4);
    let d_idx_q_raw = DevBuf::new(max_rows * INDEXER_HEADS * INDEXER_DIM * 2);
    let d_idx_w_in = DevBuf::new(max_rows * INDEXER_HEADS * 4);
    let d_idx_q_fp8 = DevBuf::new(max_rows * INDEXER_HEADS * INDEXER_DIM);
    let d_idx_w_out = DevBuf::new(max_rows * INDEXER_HEADS * 4);
    let d_cand_blocks = DevBuf::new(max_rows * CAND_TOPK_BLOCKS * 4);
    let d_topk = DevBuf::new(max_rows * INDEXER_TOPK * 4);
    let d_sink = DevBuf::new(LOCAL_HEADS * 4);
    let d_out_o = DevBuf::new(max_rows * LOCAL_HEADS * HEAD_DIM * 2);
    let d_out_rot = DevBuf::new(max_rows * LOCAL_HEADS * HEAD_DIM * 2);

    // Extra SWA metadata targets for 3-group single-launch test (SWA, ratio-1, ratio-2).
    let d_swa_idx_g1 = DevBuf::new(max_rows * cfg.swa_width() * 4);
    let d_swa_len_g1 = DevBuf::new(max_rows * 4);
    let d_swa_idx_g2 = DevBuf::new(max_rows * cfg.swa_width() * 4);
    let d_swa_len_g2 = DevBuf::new(max_rows * 4);

    d_q.upload(
        &(0..max_rows * LOCAL_HEADS * HEAD_DIM)
            .map(|k| bf16::from_f32(det_val(k + 1)))
            .collect::<Vec<_>>(),
    );
    d_kv.upload(
        &(0..max_rows * HEAD_DIM)
            .map(|k| bf16::from_f32(det_val(k + 1000)))
            .collect::<Vec<_>>(),
    );
    d_kv_f32.upload(&(0..max_rows * HEAD_DIM).map(|k| det_val(k + 2000)).collect::<Vec<_>>());
    d_gate_f32.upload(&(0..max_rows * HEAD_DIM).map(|k| det_val(k + 3000)).collect::<Vec<_>>());
    d_rms.upload(&vec![1.0f32; HEAD_DIM]);
    d_idx_k_pre.upload(
        &(0..max_rows * INDEXER_DIM)
            .map(|k| bf16::from_f32(det_val(k + 4000)))
            .collect::<Vec<_>>(),
    );
    d_idx_k_norm.upload(&vec![1.0f32; INDEXER_DIM]);
    d_idx_q_raw.upload(
        &(0..max_rows * INDEXER_HEADS * INDEXER_DIM)
            .map(|k| bf16::from_f32(det_val(k + 5000)))
            .collect::<Vec<_>>(),
    );
    d_idx_w_in.upload(&vec![0.15f32; max_rows * INDEXER_HEADS]);
    d_sink.upload(&vec![-1.0f32; LOCAL_HEADS]);

    // Identity page table for up to 4 concurrent requests.
    let mut bt_host = vec![0i32; 4 * bt_stride];
    for req in 0..4 {
        for p in 0..max_pages {
            bt_host[req * bt_stride + p] = ((p + req * 7) % max_pages) as i32;
        }
    }
    d_bt.upload(&bt_host);

    // Pre-populate realistic L20 candidate blocks (2048 blocks spread across context) and top-512 indices.
    let mut cands_host = vec![0i32; max_rows * CAND_TOPK_BLOCKS];
    for r in 0..max_rows {
        for b in 0..CAND_TOPK_BLOCKS {
            cands_host[r * CAND_TOPK_BLOCKS + b] = (b * 2) as i32;
        }
    }
    d_cand_blocks.upload(&cands_host);

    println!("=== DeepSeek V4 Flash TP2 Attention Microbenchmark (dsv4-attn, sm_121a) ===");
    println!(
        "local_heads={LOCAL_HEADS} head_dim={HEAD_DIM} swa_width={} idx_heads={INDEXER_HEADS} topk={INDEXER_TOPK} mla_splits={mla_splits} cold_l2_flush={}MiB warmup={warmup} iters={iters}",
        cfg.swa_width(),
        L2_FLUSH_BYTES / (1024 * 1024),
    );
    println!();

    // -------------------------------------------------------------------------
    // Part A: Context-independent per-row ops across rows in [1, 6, 12, 24]
    // -------------------------------------------------------------------------
    println!("1. Context-Independent Ops (Cold-DRAM CUDA Graph p50 us)");
    println!(
        "{:<6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "rows", "swa_meta", "rope_kv", "comp_cr4", "comp_cr128", "idx_k_st", "idx_q_q", "inv_rope", "inv_gmaj"
    );

    let mut per_row_base = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 4];
    for (ri, &rows) in BENCH_ROWS.iter().enumerate() {
        // Model batching: 1 req for rows=1/6, 2 reqs x 6 for rows=12, 4 reqs x 6 for rows=24.
        let (num_reqs, cu_q): (usize, Vec<i32>) = match rows {
            1 => (1, vec![0, 1]),
            6 => (1, vec![0, 6]),
            12 => (2, vec![0, 6, 12]),
            _ => (4, vec![0, 6, 12, 18, 24]),
        };
        let seqs = vec![2048i32; num_reqs];
        let pos: Vec<i64> = (0..rows).map(|t| 2000 + t as i64).collect();
        let slots: Vec<i64> = (0..rows).map(|t| 2000 + t as i64).collect();
        let cslots: Vec<i64> = (0..rows).map(|t| 1000 + (t / 4) as i64).collect();
        d_cu.upload(&cu_q);
        d_seq.upload(&seqs);
        d_pos.upload(&pos);
        d_slots.upload(&slots);
        d_cmp_slots.upload(&cslots);

        let groups = [
            SwaGroupTarget {
                slot_mapping: d_slots.ptr,
                is_valid_token: kernels.is_valid_ptr(),
                block_table: d_bt.ptr,
                block_table_stride: bt_stride,
                swa_indices: kernels.swa_indices_ptr(),
                swa_indices_stride: cfg.swa_width(),
                swa_lens: kernels.swa_lens_ptr(),
            },
            SwaGroupTarget {
                slot_mapping: d_slots.ptr,
                is_valid_token: DevicePtr::NULL,
                block_table: d_bt.ptr,
                block_table_stride: bt_stride,
                swa_indices: d_swa_idx_g1.ptr,
                swa_indices_stride: cfg.swa_width(),
                swa_lens: d_swa_len_g1.ptr,
            },
            SwaGroupTarget {
                slot_mapping: d_slots.ptr,
                is_valid_token: DevicePtr::NULL,
                block_table: d_bt.ptr,
                block_table_stride: bt_stride,
                swa_indices: d_swa_idx_g2.ptr,
                swa_indices_stride: cfg.swa_width(),
                swa_lens: d_swa_len_g2.ptr,
            },
        ];

        let meta = dsv4_attn::StepAttnMetadata {
            num_tokens: rows,
            num_reqs,
            is_causal: rows == 1,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_bt.ptr,
            slot_mapping: d_slots.ptr,
            candidate_blocks: d_cand_blocks.ptr,
        };

        let t_swa_meta = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .build_batched_swa_metadata_groups(
                    stream.0,
                    &groups,
                    d_cu.ptr,
                    d_seq.ptr,
                    DevicePtr::NULL,
                    rows,
                    num_reqs,
                    rows,
                    WINDOW_SIZE,
                    cfg.swa_width(),
                    SWA_PAGE_TOKENS,
                    rows == 1,
                )
                .unwrap();
        });

        let t_rope_kv = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .rope_and_quant_swa_kv(stream.0, d_q.ptr, d_kv.ptr, d_pos.ptr, d_swa_cache.ptr, &meta, 2)
                .unwrap();
        });

        let t_comp_cr4 = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .compress_kv_step_v4(
                    stream.0,
                    &V4CompressorStepParams {
                        kv_latent: d_kv_f32.ptr,
                        gate_logits: d_gate_f32.ptr,
                        ape: DevicePtr::NULL,
                        positions: d_pos.ptr,
                        token_to_req: kernels.token_to_req_ptr(),
                        state_slot_mapping: d_slots.ptr,
                        kv_slot_mapping: d_cmp_slots.ptr,
                        state_ring: kernels.compressor_ring_ptr(),
                        rms_norm_weight: d_rms.ptr,
                        out_pre_rope_latent: d_pre_rope.ptr,
                        compressed_kv_cache: d_cmp_cache.ptr,
                        num_tokens: rows,
                        compress_ratio: 4,
                        head_dim: HEAD_DIM,
                        coff: 1,
                        ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
                        input_is_bf16: false,
                        weight_is_bf16: false,
                        page_tokens: SWA_PAGE_TOKENS,
                        page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                    },
                )
                .unwrap();
        });

        let t_comp_cr128 = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .compress_kv_step_v4(
                    stream.0,
                    &V4CompressorStepParams {
                        kv_latent: d_kv_f32.ptr,
                        gate_logits: DevicePtr::NULL,
                        ape: DevicePtr::NULL,
                        positions: d_pos.ptr,
                        token_to_req: kernels.token_to_req_ptr(),
                        state_slot_mapping: d_slots.ptr,
                        kv_slot_mapping: d_slots.ptr,
                        state_ring: DevicePtr::NULL,
                        rms_norm_weight: d_rms.ptr,
                        out_pre_rope_latent: d_pre_rope.ptr,
                        compressed_kv_cache: d_cmp_cache.ptr,
                        num_tokens: rows,
                        compress_ratio: 1,
                        head_dim: HEAD_DIM,
                        coff: 1,
                        ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
                        input_is_bf16: false,
                        weight_is_bf16: false,
                        page_tokens: SWA_PAGE_TOKENS,
                        page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                    },
                )
                .unwrap();
        });

        let t_idx_k = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .indexer_k_norm_rope_store(
                    stream.0,
                    d_idx_k_pre.ptr,
                    d_idx_k_norm.ptr,
                    d_pos.ptr,
                    d_cmp_slots.ptr,
                    d_idx_k_cache.ptr,
                    rows,
                    4,
                    true,
                    false,
                    SWA_PAGE_TOKENS,
                    SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                )
                .unwrap();
        });

        let t_idx_q = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .indexer_q_rope_quant(
                    stream.0,
                    d_idx_q_raw.ptr,
                    d_idx_w_in.ptr,
                    d_pos.ptr,
                    d_idx_q_fp8.ptr,
                    d_idx_w_out.ptr,
                    rows,
                    4,
                    false,
                )
                .unwrap();
        });

        let t_inv_rope = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .inv_rope_with_ratio(
                    stream.0,
                    d_out_o.ptr,
                    d_pos.ptr,
                    d_out_rot.ptr,
                    rows,
                    LOCAL_GROUPS,
                    HEADS_PER_GROUP,
                    4,
                    false,
                )
                .unwrap();
        });

        let t_inv_gmaj = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
            kernels
                .inv_rope_with_ratio(
                    stream.0,
                    d_out_o.ptr,
                    d_pos.ptr,
                    d_out_rot.ptr,
                    rows,
                    LOCAL_GROUPS,
                    HEADS_PER_GROUP,
                    4,
                    true,
                )
                .unwrap();
        });

        per_row_base[ri] = (t_swa_meta, t_rope_kv, t_comp_cr4, t_comp_cr128, t_idx_k, t_idx_q, t_inv_gmaj);
        println!(
            "{:<6} {:>8.2}us {:>8.2}us {:>8.2}us {:>8.2}us {:>8.2}us {:>8.2}us {:>8.2}us {:>8.2}us",
            rows, t_swa_meta, t_rope_kv, t_comp_cr4, t_comp_cr128, t_idx_k, t_idx_q, t_inv_rope, t_inv_gmaj
        );
    }

    // -------------------------------------------------------------------------
    // Part B: Context-dependent Sparse Indexer & 4-Split Sparse MLA + 40-Layer Projection
    // -------------------------------------------------------------------------
    println!();
    println!("2. Sparse Indexer & Sparse MLA Decode vs Context Length (Cold-DRAM CUDA Graph p50 us)");
    println!(
        "{:<8} {:<5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "ctx_len",
        "rows",
        "idx_short",
        "idx_cr4",
        "idx_src",
        "idx_cand",
        "mla_swa",
        "mla_full",
        "40L_proj_ms"
    );

    for &ctx_len in &BENCH_CTXS {
        for (ri, &rows) in BENCH_ROWS.iter().enumerate() {
            let (num_reqs, cu_q): (usize, Vec<i32>) = match rows {
                1 => (1, vec![0, 1]),
                6 => (1, vec![0, 6]),
                12 => (2, vec![0, 6, 12]),
                _ => (4, vec![0, 6, 12, 18, 24]),
            };
            let is_causal = rows == 1;
            let seqs = vec![ctx_len as i32; num_reqs];
            let slots: Vec<i64> = (0..rows).map(|t| (ctx_len - rows + t) as i64).collect();
            d_cu.upload(&cu_q);
            d_seq.upload(&seqs);
            d_slots.upload(&slots);

            let meta = dsv4_attn::StepAttnMetadata {
                num_tokens: rows,
                num_reqs,
                is_causal,
                cu_seqlens_q: d_cu.ptr,
                seq_lens: d_seq.ptr,
                block_tables: d_bt.ptr,
                slot_mapping: d_slots.ptr,
                candidate_blocks: d_cand_blocks.ptr,
            };
            // Populate SWA metadata for this (ctx_len, rows).
            kernels.build_batched_swa_metadata(stream.0, &meta).unwrap();
            // Spread top-512 compressed indices across the full context so DRAM reads are realistic.
            let stride_k = ((ctx_len / 2).max(INDEXER_TOPK) / INDEXER_TOPK).max(1);
            let mut topk_host = vec![0i32; rows * INDEXER_TOPK];
            for r in 0..rows {
                for j in 0..INDEXER_TOPK {
                    topk_host[r * INDEXER_TOPK + j] = ((j * stride_k + r * 3) % ctx_len) as i32;
                }
            }
            d_topk.upload(&topk_host);
            stream.sync();

            // Short-context bypass timing (seq // cr <= 512).
            let t_idx_short = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                kernels
                    .sparse_indexer_topk_full(
                        stream.0,
                        &IndexerStepParams {
                            index_q_fp8: d_idx_q_fp8.ptr,
                            index_weights: d_idx_w_out.ptr,
                            index_k_cache: d_idx_k_cache.ptr,
                            out_topk_indices: d_topk.ptr,
                            candidate_blocks: d_cand_blocks.ptr,
                            cu_seqlens_q: d_cu.ptr,
                            seq_lens: d_seq.ptr,
                            block_tables: d_bt.ptr,
                            slot_mapping: d_slots.ptr,
                            num_tokens: rows,
                            num_reqs,
                            is_causal,
                            compress_ratio: 4,
                            max_seq_len: 2048,
                            is_candidate_source: false,
                            topk: INDEXER_TOPK,
                            block_table_stride: bt_stride,
                            k_page_tokens: SWA_PAGE_TOKENS,
                            k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                        },
                    )
                    .unwrap();
            });

            // Dense cr=4 indexer (ctx_len / 4 keys).
            let t_idx_cr4 = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                kernels
                    .sparse_indexer_topk_full(
                        stream.0,
                        &IndexerStepParams {
                            index_q_fp8: d_idx_q_fp8.ptr,
                            index_weights: d_idx_w_out.ptr,
                            index_k_cache: d_idx_k_cache.ptr,
                            out_topk_indices: d_topk.ptr,
                            candidate_blocks: DevicePtr::NULL,
                            cu_seqlens_q: d_cu.ptr,
                            seq_lens: d_seq.ptr,
                            block_tables: d_bt.ptr,
                            slot_mapping: d_slots.ptr,
                            num_tokens: rows,
                            num_reqs,
                            is_causal,
                            compress_ratio: 4,
                            max_seq_len: ctx_len,
                            is_candidate_source: false,
                            topk: INDEXER_TOPK,
                            block_table_stride: bt_stride,
                            k_page_tokens: SWA_PAGE_TOKENS,
                            k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                        },
                    )
                    .unwrap();
            });

            // Dense candidate-source indexer (ctx_len keys + top-2048 candidate block write).
            let t_idx_src = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                kernels
                    .sparse_indexer_topk_full(
                        stream.0,
                        &IndexerStepParams {
                            index_q_fp8: d_idx_q_fp8.ptr,
                            index_weights: d_idx_w_out.ptr,
                            index_k_cache: d_idx_k_cache.ptr,
                            out_topk_indices: d_topk.ptr,
                            candidate_blocks: d_cand_blocks.ptr,
                            cu_seqlens_q: d_cu.ptr,
                            seq_lens: d_seq.ptr,
                            block_tables: d_bt.ptr,
                            slot_mapping: d_slots.ptr,
                            num_tokens: rows,
                            num_reqs,
                            is_causal,
                            compress_ratio: 1,
                            max_seq_len: ctx_len,
                            is_candidate_source: true,
                            topk: INDEXER_TOPK,
                            block_table_stride: bt_stride,
                            k_page_tokens: SWA_PAGE_TOKENS,
                            k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                        },
                    )
                    .unwrap();
            });

            // L>20 (L24, L28, L32, L36): candidate-pruned when ctx_len > 16384 else dense cr=1.
            let t_idx_cand = if ctx_len > CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE {
                time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                    kernels
                        .sparse_indexer_topk_full(
                            stream.0,
                            &IndexerStepParams {
                                index_q_fp8: d_idx_q_fp8.ptr,
                                index_weights: d_idx_w_out.ptr,
                                index_k_cache: d_idx_k_cache.ptr,
                                out_topk_indices: d_topk.ptr,
                                candidate_blocks: d_cand_blocks.ptr,
                                cu_seqlens_q: d_cu.ptr,
                                seq_lens: d_seq.ptr,
                                block_tables: d_bt.ptr,
                                slot_mapping: d_slots.ptr,
                                num_tokens: rows,
                                num_reqs,
                                is_causal,
                                compress_ratio: 1,
                                max_seq_len: ctx_len,
                                is_candidate_source: false,
                                topk: INDEXER_TOPK,
                                block_table_stride: bt_stride,
                                k_page_tokens: SWA_PAGE_TOKENS,
                                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                            },
                        )
                        .unwrap();
                })
            } else {
                // Below 16K, dense cr=1 visits fewer keys than 16,384 candidates.
                time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                    kernels
                        .sparse_indexer_topk_full(
                            stream.0,
                            &IndexerStepParams {
                                index_q_fp8: d_idx_q_fp8.ptr,
                                index_weights: d_idx_w_out.ptr,
                                index_k_cache: d_idx_k_cache.ptr,
                                out_topk_indices: d_topk.ptr,
                                candidate_blocks: DevicePtr::NULL,
                                cu_seqlens_q: d_cu.ptr,
                                seq_lens: d_seq.ptr,
                                block_tables: d_bt.ptr,
                                slot_mapping: d_slots.ptr,
                                num_tokens: rows,
                                num_reqs,
                                is_causal,
                                compress_ratio: 1,
                                max_seq_len: ctx_len,
                                is_candidate_source: false,
                                topk: INDEXER_TOPK,
                                block_table_stride: bt_stride,
                                k_page_tokens: SWA_PAGE_TOKENS,
                                k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                            },
                        )
                        .unwrap();
                })
            };

            // Restore spread top-512 indices for realistic cold-DRAM MLA measurement.
            d_topk.upload(&topk_host);
            stream.sync();

            // SWA-only MLA (L0, L1): 128/133 SWA keys, 0 compressed keys.
            let t_mla_swa = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                kernels
                    .sparse_mla_forward(
                        stream.0,
                        &SparseMlaParams {
                            q: d_q.ptr,
                            swa_kv_cache: d_swa_cache.ptr,
                            swa_indices: kernels.swa_indices_ptr(),
                            swa_lens: kernels.swa_lens_ptr(),
                            swa_stride: cfg.swa_width(),
                            swa_page_tokens: SWA_PAGE_TOKENS,
                            swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                            cmp_kv_cache: DevicePtr::NULL,
                            cmp_indices: DevicePtr::NULL,
                            cmp_block_table: DevicePtr::NULL,
                            token_to_req: kernels.token_to_req_ptr(),
                            cmp_stride: 0,
                            cmp_bt_stride: 0,
                            cmp_page_tokens: SWA_PAGE_TOKENS,
                            cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                            cmp_indices_are_global: false,
                            attn_sink: d_sink.ptr,
                            out_o: d_out_o.ptr,
                            num_tokens: rows,
                            local_heads: LOCAL_HEADS,
                            num_splits: mla_splits,
                            bmm1_scale: (HEAD_DIM as f32).powf(-0.5),
                        },
                    )
                    .unwrap();
            });

            // Full Sparse MLA (L2..L39): 128/133 SWA + 512 compressed sparse keys.
            let t_mla_full = time_cold_graph_p50_us(&stream, &l2_flush, warmup, iters, || {
                kernels
                    .sparse_mla_forward(
                        stream.0,
                        &SparseMlaParams {
                            q: d_q.ptr,
                            swa_kv_cache: d_swa_cache.ptr,
                            swa_indices: kernels.swa_indices_ptr(),
                            swa_lens: kernels.swa_lens_ptr(),
                            swa_stride: cfg.swa_width(),
                            swa_page_tokens: SWA_PAGE_TOKENS,
                            swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                            cmp_kv_cache: d_cmp_cache.ptr,
                            cmp_indices: d_topk.ptr,
                            cmp_block_table: d_bt.ptr,
                            token_to_req: kernels.token_to_req_ptr(),
                            cmp_stride: INDEXER_TOPK,
                            cmp_bt_stride: bt_stride,
                            cmp_page_tokens: SWA_PAGE_TOKENS,
                            cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                            cmp_indices_are_global: false,
                            attn_sink: d_sink.ptr,
                            out_o: d_out_o.ptr,
                            num_tokens: rows,
                            local_heads: LOCAL_HEADS,
                            num_splits: mla_splits,
                            bmm1_scale: (HEAD_DIM as f32).powf(-0.5),
                        },
                    )
                    .unwrap();
            });

            // 40-layer V4 Flash attention projection:
            //   1x batched SWA metadata
            //   40x rope_and_quant_swa_kv + 40x inv_rope
            //   3x cr=4 compressor + 1x cr=128 compressor
            //   4x indexer_k_norm_rope_store + 8x indexer_q_rope_quant
            //   3x cr=4 indexer + 1x candidate-source indexer + 4x candidate-pruned indexer
            //   2x SWA-only MLA + 38x Sparse MLA
            let (t_meta, t_rope, t_c4, t_c128, t_ik, t_iq, t_inv) = per_row_base[ri];
            let proj_us = t_meta
                + 40.0 * (t_rope + t_inv)
                + 3.0 * t_c4
                + t_c128
                + 4.0 * t_ik
                + 8.0 * t_iq
                + 3.0 * t_idx_cr4
                + t_idx_src
                + 4.0 * t_idx_cand
                + 2.0 * t_mla_swa
                + 38.0 * t_mla_full;

            println!(
                "{:<8} {:<5} {:>8.1}us {:>8.1}us {:>8.1}us {:>8.1}us {:>8.1}us {:>8.1}us {:>10.2}ms",
                ctx_len,
                rows,
                t_idx_short,
                t_idx_cr4,
                t_idx_src,
                t_idx_cand,
                t_mla_swa,
                t_mla_full,
                proj_us / 1000.0
            );
        }
    }
    println!();
    println!("Reference target: vLLM v14 short-ctx decode attention = 1.28 ms/step.");
}

fn time_direct_p50_ms(
    stream: &Stream,
    l2_flush: &DevBuf,
    warmup: usize,
    iters: usize,
    mut body: impl FnMut(),
) -> f64 {
    let ev_a = TimedEvent::new();
    let ev_b = TimedEvent::new();

    for i in 0..warmup {
        cuda_ok(
            unsafe {
                dsv4_attn_memset_async(
                    l2_flush.ptr.0,
                    (i & 0xff) as c_int,
                    l2_flush.bytes,
                    stream.0 .0,
                )
            },
            "l2_flush_prefill_warmup",
        );
        body();
    }
    stream.sync();

    let mut samples = Vec::with_capacity(iters);
    for i in 0..iters {
        cuda_ok(
            unsafe {
                dsv4_attn_memset_async(
                    l2_flush.ptr.0,
                    ((i + 1) & 0xff) as c_int,
                    l2_flush.bytes,
                    stream.0 .0,
                )
            },
            "l2_flush_prefill",
        );
        ev_a.record(stream);
        body();
        ev_b.record(stream);
        ev_b.sync();
        samples.push(TimedEvent::elapsed_us(&ev_a, &ev_b) / 1000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn run_prefill_bench(chunk: usize, warmup: usize, iters: usize) {
    assert!(chunk > 0, "--prefill chunk must be > 0");
    let ctx_offsets = [0usize, 512, 1024, 1536, 32_768];
    let max_seq = ctx_offsets.iter().copied().max().unwrap() + chunk;
    let max_pages = (max_seq + SWA_PAGE_TOKENS - 1) / SWA_PAGE_TOKENS;
    let bt_stride = max_pages;

    let cfg = AttnWorkspaceConfig {
        head_dim: HEAD_DIM,
        local_heads: LOCAL_HEADS,
        window_size: WINDOW_SIZE,
        num_spec_tokens: DEFAULT_NUM_SPEC_TOKENS,
        page_tokens: SWA_PAGE_TOKENS,
        kv_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
        indexer_n_heads: INDEXER_HEADS,
        indexer_topk: INDEXER_TOPK,
        indexer_page_tokens: SWA_PAGE_TOKENS,
        indexer_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
        candidate_topk_blocks: CAND_TOPK_BLOCKS,
        candidate_block_size: CAND_BLOCK_SIZE,
        rms_norm_eps: 1e-20,
        max_tokens: chunk,
        max_reqs: 4,
        max_model_len: max_seq,
        block_table_stride: bt_stride,
        compressor_ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
        mla_decode_splits: DEFAULT_MLA_DECODE_SPLITS,
        rope: RopeConfig::default(),
    };
    let kernels = CudaAttentionKernels::new(cfg.clone()).expect("CudaAttentionKernels::new");
    let stream = Stream::new();
    let l2_flush = DevBuf::new(L2_FLUSH_BYTES);

    kernels
        .reserve_indexer_scratch(chunk, max_seq, 1)
        .expect("reserve_indexer_scratch(prefill)");

    // Allocate paged KV & FP8 indexer K-caches (cr=4 page_tokens=16, dense page_tokens=64).
    let d_swa_cache = DevBuf::new(max_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
    let d_cmp_cr4_cache = DevBuf::new(max_pages * (SWA_PAGE_TOKENS / 4) * SWA_KV_BYTES_PER_TOKEN);
    let d_cmp_dense_cache = DevBuf::new(max_pages * SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN);
    let d_idx_k_cr4 = DevBuf::new(max_pages * (SWA_PAGE_TOKENS / 4) * INDEXER_K_BYTES_PER_ROW);
    let d_idx_k_dense = DevBuf::new(max_pages * SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW);

    let mut one_kv_page = vec![0u8; SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN];
    for j in 0..SWA_PAGE_TOKENS * HEAD_DIM {
        one_kv_page[j] = ((j * 37 + 13) % 120) as u8;
    }
    for j in 0..SWA_PAGE_TOKENS * 16 {
        one_kv_page[SWA_PAGE_TOKENS * HEAD_DIM + j] = 124;
    }
    for p in (0..max_pages).step_by(8) {
        cuda_ok(
            unsafe {
                dsv4_attn_memcpy_h2d(
                    d_swa_cache.ptr.0 + (p * one_kv_page.len()) as u64,
                    one_kv_page.as_ptr() as *const c_void,
                    one_kv_page.len(),
                )
            },
            "init swa page",
        );
        cuda_ok(
            unsafe {
                dsv4_attn_memcpy_h2d(
                    d_cmp_dense_cache.ptr.0 + (p * one_kv_page.len()) as u64,
                    one_kv_page.as_ptr() as *const c_void,
                    one_kv_page.len(),
                )
            },
            "init cmp dense page",
        );
    }

    let mut one_idx_page = vec![0u8; SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW];
    for j in 0..SWA_PAGE_TOKENS * INDEXER_DIM {
        one_idx_page[j] = ((j * 29 + 7) % 110) as u8;
    }
    for r in 0..SWA_PAGE_TOKENS {
        let s = (0.05f32).to_le_bytes();
        let off = SWA_PAGE_TOKENS * INDEXER_DIM + r * 4;
        one_idx_page[off..off + 4].copy_from_slice(&s);
    }
    for p in (0..max_pages).step_by(8) {
        cuda_ok(
            unsafe {
                dsv4_attn_memcpy_h2d(
                    d_idx_k_dense.ptr.0 + (p * one_idx_page.len()) as u64,
                    one_idx_page.as_ptr() as *const c_void,
                    one_idx_page.len(),
                )
            },
            "init idx dense page",
        );
    }

    let d_q = DevBuf::new(chunk * LOCAL_HEADS * HEAD_DIM * 2);
    let d_kv = DevBuf::new(chunk * HEAD_DIM * 2);
    let d_kv_f32 = DevBuf::new(chunk * HEAD_DIM * 4);
    let d_gate_f32 = DevBuf::new(chunk * HEAD_DIM * 4);
    let d_rms = DevBuf::new(HEAD_DIM * 4);
    let d_pre_rope = DevBuf::new(chunk * HEAD_DIM * 2);
    let d_pos = DevBuf::new(chunk * 8);
    let d_slots = DevBuf::new(chunk * 8);
    let d_cmp_slots = DevBuf::new(chunk * 8);
    let d_cu = DevBuf::new(8);
    let d_seq = DevBuf::new(4);
    let d_bt = DevBuf::new(bt_stride * 4);
    let d_idx_k_pre = DevBuf::new(chunk * INDEXER_DIM * 2);
    let d_idx_k_norm = DevBuf::new(INDEXER_DIM * 4);
    let d_idx_q_raw = DevBuf::new(chunk * INDEXER_HEADS * INDEXER_DIM * 2);
    let d_idx_w_in = DevBuf::new(chunk * INDEXER_HEADS * 4);
    let d_idx_q_fp8 = DevBuf::new(chunk * INDEXER_HEADS * INDEXER_DIM);
    let d_idx_w_out = DevBuf::new(chunk * INDEXER_HEADS * 4);
    let d_cand_blocks = DevBuf::new(chunk * CAND_TOPK_BLOCKS * 4);
    let d_topk_cr4 = DevBuf::new(chunk * INDEXER_TOPK * 4);
    let d_topk_dense = DevBuf::new(chunk * INDEXER_TOPK * 4);
    let d_sink = DevBuf::new(LOCAL_HEADS * 4);
    let d_out_o = DevBuf::new(chunk * LOCAL_HEADS * HEAD_DIM * 2);
    let d_out_rot = DevBuf::new(chunk * LOCAL_HEADS * HEAD_DIM * 2);
    let d_swa_idx_g1 = DevBuf::new(chunk * cfg.swa_width() * 4);
    let d_swa_len_g1 = DevBuf::new(chunk * 4);
    let d_swa_idx_g2 = DevBuf::new(chunk * cfg.swa_width() * 4);
    let d_swa_len_g2 = DevBuf::new(chunk * 4);

    d_q.upload(
        &(0..chunk * LOCAL_HEADS * HEAD_DIM)
            .map(|k| bf16::from_f32(det_val(k + 1)))
            .collect::<Vec<_>>(),
    );
    d_kv.upload(
        &(0..chunk * HEAD_DIM)
            .map(|k| bf16::from_f32(det_val(k + 1000)))
            .collect::<Vec<_>>(),
    );
    d_kv_f32.upload(&(0..chunk * HEAD_DIM).map(|k| det_val(k + 2000)).collect::<Vec<_>>());
    d_gate_f32.upload(&(0..chunk * HEAD_DIM).map(|k| det_val(k + 3000)).collect::<Vec<_>>());
    d_rms.upload(&vec![1.0f32; HEAD_DIM]);
    d_idx_k_pre.upload(
        &(0..chunk * INDEXER_DIM)
            .map(|k| bf16::from_f32(det_val(k + 4000)))
            .collect::<Vec<_>>(),
    );
    d_idx_k_norm.upload(&vec![1.0f32; INDEXER_DIM]);
    d_idx_q_raw.upload(
        &(0..chunk * INDEXER_HEADS * INDEXER_DIM)
            .map(|k| bf16::from_f32(det_val(k + 5000)))
            .collect::<Vec<_>>(),
    );
    d_idx_w_in.upload(&vec![0.15f32; chunk * INDEXER_HEADS]);
    d_sink.upload(&vec![-1.0f32; LOCAL_HEADS]);

    let bt_host: Vec<i32> = (0..bt_stride).map(|p| p as i32).collect();
    d_bt.upload(&bt_host);
    d_cu.upload(&[0i32, chunk as i32]);

    println!("=== DeepSeek V4 Flash TP2 Causal Prefill Attention Benchmark (dsv4-attn, sm_121a) ===");
    println!(
        "chunk={chunk} local_heads={LOCAL_HEADS} head_dim={HEAD_DIM} idx_heads={INDEXER_HEADS} topk={INDEXER_TOPK} cold_l2_flush={}MiB warmup={warmup} iters={iters}",
        L2_FLUSH_BYTES / (1024 * 1024),
    );
    println!();

    // Context-independent prefill chunk ops (ms, p50).
    let pos0: Vec<i64> = (0..chunk).map(|t| t as i64).collect();
    let slots0: Vec<i64> = (0..chunk).map(|t| t as i64).collect();
    let cslots0: Vec<i64> = (0..chunk).map(|t| (t / 4) as i64).collect();
    d_pos.upload(&pos0);
    d_slots.upload(&slots0);
    d_cmp_slots.upload(&cslots0);
    d_seq.upload(&[chunk as i32]);

    let groups = [
        SwaGroupTarget {
            slot_mapping: d_slots.ptr,
            is_valid_token: kernels.is_valid_ptr(),
            block_table: d_bt.ptr,
            block_table_stride: bt_stride,
            swa_indices: kernels.swa_indices_ptr(),
            swa_indices_stride: cfg.swa_width(),
            swa_lens: kernels.swa_lens_ptr(),
        },
        SwaGroupTarget {
            slot_mapping: d_slots.ptr,
            is_valid_token: DevicePtr::NULL,
            block_table: d_bt.ptr,
            block_table_stride: bt_stride,
            swa_indices: d_swa_idx_g1.ptr,
            swa_indices_stride: cfg.swa_width(),
            swa_lens: d_swa_len_g1.ptr,
        },
        SwaGroupTarget {
            slot_mapping: d_slots.ptr,
            is_valid_token: DevicePtr::NULL,
            block_table: d_bt.ptr,
            block_table_stride: bt_stride,
            swa_indices: d_swa_idx_g2.ptr,
            swa_indices_stride: cfg.swa_width(),
            swa_lens: d_swa_len_g2.ptr,
        },
    ];

    let meta0 = dsv4_attn::StepAttnMetadata {
        num_tokens: chunk,
        num_reqs: 1,
        is_causal: true,
        cu_seqlens_q: d_cu.ptr,
        seq_lens: d_seq.ptr,
        block_tables: d_bt.ptr,
        slot_mapping: d_slots.ptr,
        candidate_blocks: d_cand_blocks.ptr,
    };

    let t_swa_meta = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .build_batched_swa_metadata_groups(
                stream.0,
                &groups,
                d_cu.ptr,
                d_seq.ptr,
                DevicePtr::NULL,
                chunk,
                1,
                chunk,
                WINDOW_SIZE,
                cfg.swa_width(),
                SWA_PAGE_TOKENS,
                true,
            )
            .unwrap();
    });
    let t_rope_kv = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .rope_and_quant_swa_kv(
                stream.0,
                d_q.ptr,
                d_kv.ptr,
                d_pos.ptr,
                d_swa_cache.ptr,
                &meta0,
                2,
            )
            .unwrap();
    });
    let t_comp_cr4 = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_kv_f32.ptr,
                    gate_logits: d_gate_f32.ptr,
                    ape: DevicePtr::NULL,
                    positions: d_pos.ptr,
                    token_to_req: kernels.token_to_req_ptr(),
                    state_slot_mapping: d_slots.ptr,
                    kv_slot_mapping: d_cmp_slots.ptr,
                    state_ring: kernels.compressor_ring_ptr(),
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_pre_rope.ptr,
                    compressed_kv_cache: d_cmp_cr4_cache.ptr,
                    num_tokens: chunk,
                    compress_ratio: 4,
                    head_dim: HEAD_DIM,
                    coff: 1,
                    ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: SWA_PAGE_TOKENS / 4,
                    page_stride_bytes: (SWA_PAGE_TOKENS / 4) * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();
    });
    let t_comp_cr128 = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .compress_kv_step_v4(
                stream.0,
                &V4CompressorStepParams {
                    kv_latent: d_kv_f32.ptr,
                    gate_logits: DevicePtr::NULL,
                    ape: DevicePtr::NULL,
                    positions: d_pos.ptr,
                    token_to_req: kernels.token_to_req_ptr(),
                    state_slot_mapping: d_slots.ptr,
                    kv_slot_mapping: d_slots.ptr,
                    state_ring: DevicePtr::NULL,
                    rms_norm_weight: d_rms.ptr,
                    out_pre_rope_latent: d_pre_rope.ptr,
                    compressed_kv_cache: d_cmp_dense_cache.ptr,
                    num_tokens: chunk,
                    compress_ratio: 1,
                    head_dim: HEAD_DIM,
                    coff: 1,
                    ring_capacity: DEFAULT_COMPRESSOR_RING_CAP,
                    input_is_bf16: false,
                    weight_is_bf16: false,
                    page_tokens: SWA_PAGE_TOKENS,
                    page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                },
            )
            .unwrap();
    });
    let t_idx_k = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .indexer_k_norm_rope_store(
                stream.0,
                d_idx_k_pre.ptr,
                d_idx_k_norm.ptr,
                d_pos.ptr,
                d_cmp_slots.ptr,
                d_idx_k_cr4.ptr,
                chunk,
                4,
                true,
                false,
                SWA_PAGE_TOKENS / 4,
                (SWA_PAGE_TOKENS / 4) * INDEXER_K_BYTES_PER_ROW,
            )
            .unwrap();
    });
    let t_idx_q = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .indexer_q_rope_quant(
                stream.0,
                d_idx_q_raw.ptr,
                d_idx_w_in.ptr,
                d_pos.ptr,
                d_idx_q_fp8.ptr,
                d_idx_w_out.ptr,
                chunk,
                4,
                false,
            )
            .unwrap();
    });
    let t_inv_gmaj = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
        kernels
            .inv_rope_with_ratio(
                stream.0,
                d_out_o.ptr,
                d_pos.ptr,
                d_out_rot.ptr,
                chunk,
                LOCAL_GROUPS,
                HEADS_PER_GROUP,
                4,
                true,
            )
            .unwrap();
    });

    println!("1. Context-Independent Prefill Ops (chunk={chunk}, Cold-DRAM p50 ms)");
    println!(
        "{:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "swa_meta", "rope_kv", "comp_cr4", "comp_cr128", "idx_k_st", "idx_q_q", "inv_gmaj"
    );
    println!(
        "{:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms",
        t_swa_meta, t_rope_kv, t_comp_cr4, t_comp_cr128, t_idx_k, t_idx_q, t_inv_gmaj
    );

    println!();
    println!("2. Causal Prefill Indexer & Sparse MLA vs ctx_offset (chunk={chunk}, Cold-DRAM p50 ms)");
    println!(
        "{:<8} {:<8} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>11}",
        "offset",
        "seq_len",
        "idx_cr4",
        "idx_src",
        "idx_cand",
        "mla_swa",
        "mla_cr4",
        "mla_dense",
        "40L_chunk"
    );

    let mut pp2048_total_ms = 0.0f64;
    for &offset in &ctx_offsets {
        let seq_len = offset + chunk;
        let pos: Vec<i64> = (offset..seq_len).map(|p| p as i64).collect();
        let slots: Vec<i64> = (offset..seq_len).map(|p| p as i64).collect();
        d_pos.upload(&pos);
        d_slots.upload(&slots);
        d_seq.upload(&[seq_len as i32]);

        let meta = dsv4_attn::StepAttnMetadata {
            num_tokens: chunk,
            num_reqs: 1,
            is_causal: true,
            cu_seqlens_q: d_cu.ptr,
            seq_lens: d_seq.ptr,
            block_tables: d_bt.ptr,
            slot_mapping: d_slots.ptr,
            candidate_blocks: d_cand_blocks.ptr,
        };
        kernels.build_batched_swa_metadata(stream.0, &meta).unwrap();
        stream.sync();

        let t_idx_cr4 = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_indexer_topk_full(
                    stream.0,
                    &IndexerStepParams {
                        index_q_fp8: d_idx_q_fp8.ptr,
                        index_weights: d_idx_w_out.ptr,
                        index_k_cache: d_idx_k_cr4.ptr,
                        out_topk_indices: d_topk_cr4.ptr,
                        candidate_blocks: DevicePtr::NULL,
                        cu_seqlens_q: d_cu.ptr,
                        seq_lens: d_seq.ptr,
                        block_tables: d_bt.ptr,
                        slot_mapping: d_slots.ptr,
                        num_tokens: chunk,
                        num_reqs: 1,
                        is_causal: true,
                        compress_ratio: 4,
                        max_seq_len: seq_len,
                        is_candidate_source: false,
                        topk: INDEXER_TOPK,
                        block_table_stride: bt_stride,
                        k_page_tokens: SWA_PAGE_TOKENS / 4,
                        k_page_stride_bytes: (SWA_PAGE_TOKENS / 4) * INDEXER_K_BYTES_PER_ROW,
                    },
                )
                .unwrap();
        });

        let t_idx_src = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_indexer_topk_full(
                    stream.0,
                    &IndexerStepParams {
                        index_q_fp8: d_idx_q_fp8.ptr,
                        index_weights: d_idx_w_out.ptr,
                        index_k_cache: d_idx_k_dense.ptr,
                        out_topk_indices: d_topk_dense.ptr,
                        candidate_blocks: d_cand_blocks.ptr,
                        cu_seqlens_q: d_cu.ptr,
                        seq_lens: d_seq.ptr,
                        block_tables: d_bt.ptr,
                        slot_mapping: d_slots.ptr,
                        num_tokens: chunk,
                        num_reqs: 1,
                        is_causal: true,
                        compress_ratio: 1,
                        max_seq_len: seq_len,
                        is_candidate_source: true,
                        topk: INDEXER_TOPK,
                        block_table_stride: bt_stride,
                        k_page_tokens: SWA_PAGE_TOKENS,
                        k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                    },
                )
                .unwrap();
        });

        let use_cand = seq_len > CAND_TOPK_BLOCKS * CAND_BLOCK_SIZE;
        let t_idx_cand = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_indexer_topk_full(
                    stream.0,
                    &IndexerStepParams {
                        index_q_fp8: d_idx_q_fp8.ptr,
                        index_weights: d_idx_w_out.ptr,
                        index_k_cache: d_idx_k_dense.ptr,
                        out_topk_indices: d_topk_dense.ptr,
                        candidate_blocks: if use_cand {
                            d_cand_blocks.ptr
                        } else {
                            DevicePtr::NULL
                        },
                        cu_seqlens_q: d_cu.ptr,
                        seq_lens: d_seq.ptr,
                        block_tables: d_bt.ptr,
                        slot_mapping: d_slots.ptr,
                        num_tokens: chunk,
                        num_reqs: 1,
                        is_causal: true,
                        compress_ratio: 1,
                        max_seq_len: seq_len,
                        is_candidate_source: false,
                        topk: INDEXER_TOPK,
                        block_table_stride: bt_stride,
                        k_page_tokens: SWA_PAGE_TOKENS,
                        k_page_stride_bytes: SWA_PAGE_TOKENS * INDEXER_K_BYTES_PER_ROW,
                    },
                )
                .unwrap();
        });

        // Use real indexer-produced causal topk_cr4 / topk_dense (with exact valid causal counts!)
        let t_mla_swa = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_mla_forward(
                    stream.0,
                    &SparseMlaParams {
                        q: d_q.ptr,
                        swa_kv_cache: d_swa_cache.ptr,
                        swa_indices: kernels.swa_indices_ptr(),
                        swa_lens: kernels.swa_lens_ptr(),
                        swa_stride: cfg.swa_width(),
                        swa_page_tokens: SWA_PAGE_TOKENS,
                        swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                        cmp_kv_cache: DevicePtr::NULL,
                        cmp_indices: DevicePtr::NULL,
                        cmp_block_table: DevicePtr::NULL,
                        token_to_req: kernels.token_to_req_ptr(),
                        cmp_stride: 0,
                        cmp_bt_stride: 0,
                        cmp_page_tokens: SWA_PAGE_TOKENS,
                        cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                        cmp_indices_are_global: false,
                        attn_sink: d_sink.ptr,
                        out_o: d_out_o.ptr,
                        num_tokens: chunk,
                        local_heads: LOCAL_HEADS,
                        num_splits: 1,
                        bmm1_scale: (HEAD_DIM as f32).powf(-0.5),
                    },
                )
                .unwrap();
        });

        let t_mla_cr4 = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_mla_forward(
                    stream.0,
                    &SparseMlaParams {
                        q: d_q.ptr,
                        swa_kv_cache: d_swa_cache.ptr,
                        swa_indices: kernels.swa_indices_ptr(),
                        swa_lens: kernels.swa_lens_ptr(),
                        swa_stride: cfg.swa_width(),
                        swa_page_tokens: SWA_PAGE_TOKENS,
                        swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                        cmp_kv_cache: d_cmp_cr4_cache.ptr,
                        cmp_indices: d_topk_cr4.ptr,
                        cmp_block_table: d_bt.ptr,
                        token_to_req: kernels.token_to_req_ptr(),
                        cmp_stride: INDEXER_TOPK,
                        cmp_bt_stride: bt_stride,
                        cmp_page_tokens: SWA_PAGE_TOKENS / 4,
                        cmp_page_stride_bytes: (SWA_PAGE_TOKENS / 4) * SWA_KV_BYTES_PER_TOKEN,
                        cmp_indices_are_global: false,
                        attn_sink: d_sink.ptr,
                        out_o: d_out_o.ptr,
                        num_tokens: chunk,
                        local_heads: LOCAL_HEADS,
                        num_splits: 1,
                        bmm1_scale: (HEAD_DIM as f32).powf(-0.5),
                    },
                )
                .unwrap();
        });

        let t_mla_dense = time_direct_p50_ms(&stream, &l2_flush, warmup, iters, || {
            kernels
                .sparse_mla_forward(
                    stream.0,
                    &SparseMlaParams {
                        q: d_q.ptr,
                        swa_kv_cache: d_swa_cache.ptr,
                        swa_indices: kernels.swa_indices_ptr(),
                        swa_lens: kernels.swa_lens_ptr(),
                        swa_stride: cfg.swa_width(),
                        swa_page_tokens: SWA_PAGE_TOKENS,
                        swa_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                        cmp_kv_cache: d_cmp_dense_cache.ptr,
                        cmp_indices: d_topk_dense.ptr,
                        cmp_block_table: d_bt.ptr,
                        token_to_req: kernels.token_to_req_ptr(),
                        cmp_stride: INDEXER_TOPK,
                        cmp_bt_stride: bt_stride,
                        cmp_page_tokens: SWA_PAGE_TOKENS,
                        cmp_page_stride_bytes: SWA_PAGE_TOKENS * SWA_KV_BYTES_PER_TOKEN,
                        cmp_indices_are_global: false,
                        attn_sink: d_sink.ptr,
                        out_o: d_out_o.ptr,
                        num_tokens: chunk,
                        local_heads: LOCAL_HEADS,
                        num_splits: 1,
                        bmm1_scale: (HEAD_DIM as f32).powf(-0.5),
                    },
                )
                .unwrap();
        });

        // 40-layer projection for this prefill chunk:
        //   1x swa_meta + 40x (rope_kv + inv_gmaj) + 3x comp_cr4 + 1x comp_cr128 + 4x idx_k + 8x idx_q
        //   + 3x idx_cr4 + 1x idx_src + 4x idx_cand
        //   + 2x mla_swa + 18x mla_cr4 + 20x mla_dense
        let chunk_40l_ms = t_swa_meta
            + 40.0 * (t_rope_kv + t_inv_gmaj)
            + 3.0 * t_comp_cr4
            + t_comp_cr128
            + 4.0 * t_idx_k
            + 8.0 * t_idx_q
            + 3.0 * t_idx_cr4
            + t_idx_src
            + 4.0 * t_idx_cand
            + 2.0 * t_mla_swa
            + 18.0 * t_mla_cr4
            + 20.0 * t_mla_dense;

        if offset < 2048 {
            pp2048_total_ms += chunk_40l_ms;
        }
        println!(
            "{:<8} {:<8} {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>8.3}ms {:>8.3}ms {:>9.2}ms",
            offset,
            seq_len,
            t_idx_cr4,
            t_idx_src,
            t_idx_cand,
            t_mla_swa,
            t_mla_cr4,
            t_mla_dense,
            chunk_40l_ms
        );
    }
    println!();
    println!(
        "Total 40-layer causal attention prefill for pp=2048 (4 x {chunk} chunks, offsets 0/512/1024/1536): {:.2} ms (target: < 150 ms)",
        pp2048_total_ms
    );
}
