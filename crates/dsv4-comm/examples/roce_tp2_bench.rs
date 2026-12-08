// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Inter-node dual-rail 200GbE RoCE TP2 benchmark for `dsv4-comm`.
//!
//! Zero hardcoded hostnames or IPs: supply `--tp-rank`, `--tp-size`, and `--rendezvous`
//! via CLI flags or env vars (`DSV4_TP_RANK`, `DSV4_TP_SIZE`, `DSV4_RENDEZVOUS`).
//!
//! Benchmarks inside CUDA graphs (with GPU event timing + exact bit-identical cross-rank
//! verification):
//!   1. `all_reduce_inplace` and `all_reduce_from_mailbox` for rows [1, 2, 4, 6, 12, 24] x 5120 BF16.
//!   2. `all_gather_bytes` for V4 Flash `[T, 3072]` BF16 (`T in [1, 2, 4, 6, 12, 24]`).
//!   3. Rank-local `greedy_argmax` for `[rows, 64640]` BF16 (`rows in [1, 2, 4, 6, 12, 24]`).

use dsv4_comm::{allowed_cpus, CommBackend, RoceConfig, RoceOneshotComm};
use dsv4_core::{DType, DevicePtr};
use dsv4_cuda::CudaStream;
use half::bf16;
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::net::TcpListener;
use std::process;
use std::thread;
use std::time::{Duration, Instant};

const HIDDEN_SIZE: usize = 5120;
const AG_ROW_ELEMS: usize = 3072; // 6144 B/tok BF16 (e.g. compressor / indexer AG)
const LOCAL_VOCAB: usize = 64_640; // DeepSeek V4 Flash 129,280 / 2
const BENCH_ROWS: [usize; 6] = [1, 2, 4, 6, 12, 24];

extern "C" {
    fn dsv4_comm_device_malloc_zero(bytes: usize, out_dev: *mut u64) -> c_int;
    fn dsv4_comm_device_free(dev: u64) -> c_int;
    fn dsv4_comm_memcpy_h2d(dst: u64, src: *const c_void, bytes: usize) -> c_int;
    fn dsv4_comm_memcpy_d2h(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
    fn dsv4_comm_stream_create(out_stream: *mut u64) -> c_int;
    fn dsv4_comm_stream_destroy(stream_raw: u64) -> c_int;
    fn dsv4_comm_stream_sync(stream_raw: u64) -> c_int;
    fn dsv4_comm_stream_begin_capture(stream_raw: u64) -> c_int;
    fn dsv4_comm_stream_end_capture_instantiate(stream_raw: u64, out_exec: *mut u64) -> c_int;
    fn dsv4_comm_graph_launch(exec_raw: u64, stream_raw: u64) -> c_int;
    fn dsv4_comm_graph_destroy(exec_raw: u64) -> c_int;
    fn dsv4_comm_event_create_timed(out_event: *mut u64) -> c_int;
    fn dsv4_comm_event_destroy(event_raw: u64) -> c_int;
    fn dsv4_comm_event_record(event_raw: u64, stream_raw: u64) -> c_int;
    fn dsv4_comm_event_sync(event_raw: u64) -> c_int;
    fn dsv4_comm_event_elapsed_ms(start_raw: u64, stop_raw: u64, out_ms: *mut f32) -> c_int;
    fn dsv4_comm_cuda_err_str(code: c_int) -> *const c_char;
}

fn cuda_ok(code: c_int, op: &str) {
    if code != 0 {
        let msg = unsafe {
            let p = dsv4_comm_cuda_err_str(code);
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
            unsafe { dsv4_comm_device_malloc_zero(bytes.max(16), &mut raw) },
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
            unsafe { dsv4_comm_memcpy_h2d(self.ptr.0, data.as_ptr() as *const c_void, n) },
            "cudaMemcpyH2D",
        );
    }

    fn download<T: Copy + Default>(&self, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        let n = std::mem::size_of_val(out.as_slice());
        assert!(n <= self.bytes);
        cuda_ok(
            unsafe { dsv4_comm_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr.0, n) },
            "cudaMemcpyD2H",
        );
        out
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_comm_device_free(self.ptr.0);
        }
    }
}

struct Stream(CudaStream);

impl Stream {
    fn new() -> Self {
        let mut raw = 0u64;
        cuda_ok(unsafe { dsv4_comm_stream_create(&mut raw) }, "stream_create");
        Self(CudaStream(raw))
    }

    fn sync(&self) {
        cuda_ok(unsafe { dsv4_comm_stream_sync(self.0 .0) }, "stream_sync");
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_comm_stream_destroy(self.0 .0);
        }
    }
}

struct TimedEvent(u64);

impl TimedEvent {
    fn new() -> Self {
        let mut raw = 0u64;
        cuda_ok(
            unsafe { dsv4_comm_event_create_timed(&mut raw) },
            "event_create_timed",
        );
        Self(raw)
    }

    fn record(&self, stream: &Stream) {
        cuda_ok(
            unsafe { dsv4_comm_event_record(self.0, stream.0 .0) },
            "event_record",
        );
    }

    fn sync(&self) {
        cuda_ok(unsafe { dsv4_comm_event_sync(self.0) }, "event_sync");
    }

    fn elapsed_us(start: &Self, stop: &Self) -> f64 {
        let mut ms = 0.0f32;
        cuda_ok(
            unsafe { dsv4_comm_event_elapsed_ms(start.0, stop.0, &mut ms) },
            "event_elapsed",
        );
        (ms as f64) * 1000.0
    }
}

impl Drop for TimedEvent {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_comm_event_destroy(self.0);
        }
    }
}

struct GraphExec(u64);

impl GraphExec {
    fn capture(stream: &Stream, body: impl FnOnce()) -> Self {
        cuda_ok(
            unsafe { dsv4_comm_stream_begin_capture(stream.0 .0) },
            "stream_begin_capture",
        );
        body();
        let mut exec = 0u64;
        cuda_ok(
            unsafe { dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut exec) },
            "stream_end_capture_instantiate",
        );
        Self(exec)
    }

    fn launch(&self, stream: &Stream) {
        cuda_ok(
            unsafe { dsv4_comm_graph_launch(self.0, stream.0 .0) },
            "graph_launch",
        );
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe {
            let _ = dsv4_comm_graph_destroy(self.0);
        }
    }
}

#[derive(Debug, Clone)]
struct BenchArgs {
    tp_rank: usize,
    tp_size: usize,
    rendezvous: String,
    hcas: Vec<String>,
    gid_index: Option<u32>,
    proxy_cpu: Option<usize>,
    isolate_proxy_cpu: bool,
    warmup: usize,
    iters: usize,
    graph_ops: usize,
    bootstrap_timeout_s: u64,
    self_test: bool,
}

fn usage_and_exit() -> ! {
    eprintln!(
        "Usage: roce_tp2_bench --tp-rank <R> --tp-size <W> --rendezvous <HOST:PORT> [options]\n\
         \n\
         Options (or env fallbacks):\n\
           --tp-rank <R>           Rank in 0..tp_size (env: DSV4_TP_RANK)\n\
           --tp-size <W>           World size 2..=16 (env: DSV4_TP_SIZE, default: 2)\n\
           --rendezvous <H:P>      TCP bootstrap endpoint (env: DSV4_RENDEZVOUS)\n\
           --hcas <A,B>            Comma-separated RoCE HCAs (env: DSV4_ROCE_HCAS; default: auto)\n\
           --gid-index <N>         RoCEv2 GID index (env: DSV4_ROCE_GID_INDEX; default: auto)\n\
           --proxy-cpu <N>         CPU core for RDMA proxy (env: DSV4_PROXY_CPU; default: auto X925)\n\
           --isolate-proxy-cpu     Evict other process threads from proxy CPU\n\
           --warmup <N>            Warmup graph launches per shape (default: 10)\n\
           --iters <N>             Timed graph launches per shape (default: 50)\n\
           --graph-ops <K>         Even number of collectives per CUDA graph (default: 32)\n\
           --timeout-secs <S>      Bootstrap connect timeout in seconds (default: 60)\n\
           --self-test             Run 2-thread single-GPU loopback smoke test on 127.0.0.1"
    );
    process::exit(2);
}

fn parse_args() -> BenchArgs {
    let mut tp_rank: Option<usize> = env::var("DSV4_TP_RANK").ok().and_then(|s| s.parse().ok());
    let mut tp_size: usize = env::var("DSV4_TP_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let mut rendezvous: Option<String> = env::var("DSV4_RENDEZVOUS").ok();
    let mut hcas: Vec<String> = env::var("DSV4_ROCE_HCAS")
        .or_else(|_| env::var("DSV4_ROCE_HCA"))
        .ok()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut gid_index: Option<u32> = env::var("DSV4_ROCE_GID_INDEX")
        .ok()
        .and_then(|s| s.parse().ok());
    let mut proxy_cpu: Option<usize> = env::var("DSV4_PROXY_CPU").ok().and_then(|s| s.parse().ok());
    let mut isolate_proxy_cpu = false;
    let mut warmup = 10usize;
    let mut iters = 50usize;
    let mut graph_ops = 32usize;
    let mut bootstrap_timeout_s = 60u64;
    let mut self_test = false;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> String {
            *idx += 1;
            if *idx >= args.len() {
                eprintln!("missing value for {name}");
                usage_and_exit();
            }
            args[*idx].clone()
        };
        match flag {
            "-h" | "--help" => usage_and_exit(),
            "--tp-rank" => tp_rank = Some(next_val(&mut i, flag).parse().expect("invalid --tp-rank")),
            "--tp-size" => tp_size = next_val(&mut i, flag).parse().expect("invalid --tp-size"),
            "--rendezvous" => rendezvous = Some(next_val(&mut i, flag)),
            "--hcas" => {
                hcas = next_val(&mut i, flag)
                    .split(',')
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            "--gid-index" => {
                gid_index = Some(next_val(&mut i, flag).parse().expect("invalid --gid-index"))
            }
            "--proxy-cpu" => {
                proxy_cpu = Some(next_val(&mut i, flag).parse().expect("invalid --proxy-cpu"))
            }
            "--isolate-proxy-cpu" => isolate_proxy_cpu = true,
            "--warmup" => warmup = next_val(&mut i, flag).parse().expect("invalid --warmup"),
            "--iters" => iters = next_val(&mut i, flag).parse().expect("invalid --iters"),
            "--graph-ops" => {
                graph_ops = next_val(&mut i, flag).parse().expect("invalid --graph-ops")
            }
            "--timeout-secs" => {
                bootstrap_timeout_s = next_val(&mut i, flag)
                    .parse()
                    .expect("invalid --timeout-secs")
            }
            "--self-test" => self_test = true,
            other => {
                eprintln!("unknown argument: {other}");
                usage_and_exit();
            }
        }
        i += 1;
    }

    if graph_ops == 0 || graph_ops % 2 != 0 {
        eprintln!("error: --graph-ops must be a positive even integer (got {graph_ops})");
        process::exit(2);
    }

    if self_test {
        return BenchArgs {
            tp_rank: 0,
            tp_size: 2,
            rendezvous: String::new(),
            hcas,
            gid_index,
            proxy_cpu: None,
            isolate_proxy_cpu: false,
            warmup: warmup.min(2),
            iters: iters.min(5),
            graph_ops: graph_ops.min(8),
            bootstrap_timeout_s,
            self_test: true,
        };
    }

    let tp_rank = match tp_rank {
        Some(r) => r,
        None => {
            eprintln!("error: --tp-rank (or DSV4_TP_RANK) is required");
            usage_and_exit();
        }
    };
    let rendezvous = match rendezvous {
        Some(a) if !a.trim().is_empty() => a,
        _ => {
            eprintln!("error: --rendezvous (or DSV4_RENDEZVOUS) is required");
            usage_and_exit();
        }
    };

    BenchArgs {
        tp_rank,
        tp_size,
        rendezvous,
        hcas,
        gid_index,
        proxy_cpu,
        isolate_proxy_cpu,
        warmup,
        iters,
        graph_ops,
        bootstrap_timeout_s,
        self_test: false,
    }
}

fn fnv1a_bf16(data: &[bf16]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in data {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn bf16_rank_val(rank: usize, idx: usize) -> bf16 {
    let base = ((idx % 127) as f32 - 63.0) * 0.03125;
    let shifted = base * (1.0 + 0.25 * rank as f32) + (rank as f32) * 0.375;
    bf16::from_f32(shifted)
}

fn expected_bf16_sum(tp_size: usize, idx: usize) -> bf16 {
    let mut acc = 0.0f32;
    for r in 0..tp_size {
        acc += bf16_rank_val(r, idx).to_f32();
    }
    bf16::from_f32(acc)
}

/// Verify all ranks hold the exact same 64-bit hash via an 8B RoCE all-gather.
fn verify_cross_rank_hash(
    comm: &RoceOneshotComm,
    stream: &Stream,
    local_hash: u64,
    label: &str,
) {
    let d_in = DevBuf::new(8);
    let d_out = DevBuf::new(8 * comm.tp_size());
    d_in.upload(&[local_hash]);
    comm.control_barrier().expect("barrier(hash)");
    comm.all_gather_bytes(stream.0, d_in.ptr, d_out.ptr, 8)
        .expect("all_gather_bytes(hash)");
    stream.sync();
    comm.check_health().expect("check_health(hash)");
    let hashes = d_out.download::<u64>(comm.tp_size());
    for (r, &h) in hashes.iter().enumerate() {
        assert_eq!(
            h, hashes[0],
            "{label}: bit-identity mismatch across ranks! rank 0={:#018x}, rank {r}={:#018x}",
            hashes[0], h
        );
    }
}

struct LatencyStats {
    p50_us: f64,
    mean_us: f64,
    min_us: f64,
    p95_us: f64,
}

fn summarize_us(samples: &mut [f64]) -> LatencyStats {
    samples.sort_by(|a, b| a.total_cmp(b));
    let n = samples.len();
    let mean_us = samples.iter().sum::<f64>() / n as f64;
    let p50_us = samples[n / 2];
    let p95_us = samples[((n * 95) / 100).min(n - 1)];
    let min_us = samples[0];
    LatencyStats {
        p50_us,
        mean_us,
        min_us,
        p95_us,
    }
}

fn time_graph_op(
    comm: &RoceOneshotComm,
    stream: &Stream,
    graph: &GraphExec,
    graph_ops: usize,
    warmup: usize,
    iters: usize,
) -> LatencyStats {
    let ev_start = TimedEvent::new();
    let ev_stop = TimedEvent::new();

    comm.control_barrier().expect("barrier(warmup)");
    for _ in 0..warmup {
        graph.launch(stream);
    }
    stream.sync();
    comm.check_health().expect("check_health(warmup)");

    comm.control_barrier().expect("barrier(timed)");
    let mut per_op_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        ev_start.record(stream);
        graph.launch(stream);
        ev_stop.record(stream);
        ev_stop.sync();
        let elapsed_us = TimedEvent::elapsed_us(&ev_start, &ev_stop);
        per_op_us.push(elapsed_us / graph_ops as f64);
    }
    comm.check_health().expect("check_health(timed)");
    summarize_us(&mut per_op_us)
}

fn v8_ref_note(rows: usize) -> &'static str {
    match rows {
        1 => "9.70 us (v8)",
        6 => "14.75 us (v8)",
        12 => "19.62 us (v8)",
        _ => "-",
    }
}

fn main() {
    let args = parse_args();
    if args.self_test {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback port");
        let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
        drop(listener);
        let allowed: Vec<usize> = allowed_cpus().expect("allowed_cpus").into_iter().collect();
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let mut rargs = args.clone();
            rargs.tp_rank = rank;
            rargs.tp_size = 2;
            rargs.rendezvous = addr.clone();
            rargs.proxy_cpu = Some(allowed[allowed.len().saturating_sub(1 + rank)]);
            handles.push(thread::spawn(move || run_rank(rargs)));
        }
        for h in handles {
            h.join().expect("self-test rank panicked");
        }
        return;
    }
    run_rank(args);
}

fn bench_allreduce(comm: &RoceOneshotComm, stream: &Stream, args: &BenchArgs) {
    if args.tp_rank == 0 {
        println!();
        println!(
            "1. One-Shot AllReduce BF16 [rows x {}] (CUDA Graph, GPU event timing; v8 ref: 9.70 / 14.75 / 19.62 us)",
            HIDDEN_SIZE
        );
        println!(
            "{:<6} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>14}",
            "rows",
            "bytes",
            "inplace p50",
            "inplace avg",
            "mailbox p50",
            "mailbox avg",
            "mbx min",
            "bit-exact",
            "reference"
        );
    }

    for &rows in &BENCH_ROWS {
        let elems = rows * HIDDEN_SIZE;
        let nbytes = elems * 2;
        let local_vals: Vec<bf16> = (0..elems).map(|i| bf16_rank_val(args.tp_rank, i)).collect();

        let d_verify = DevBuf::new(nbytes);
        d_verify.upload(&local_vals);
        comm.control_barrier().expect("barrier(ar_verify)");
        comm.all_reduce_inplace(stream.0, d_verify.ptr, elems, DType::Bf16)
            .expect("all_reduce_inplace(verify)");
        stream.sync();
        comm.check_health().expect("check_health(ar_verify)");
        let got_inplace = d_verify.download::<bf16>(elems);
        for i in 0..elems {
            let exp = expected_bf16_sum(args.tp_size, i);
            assert_eq!(
                got_inplace[i].to_bits(),
                exp.to_bits(),
                "rank {} all_reduce_inplace mismatch at rows={rows} idx={i}",
                args.tp_rank
            );
        }
        verify_cross_rank_hash(
            comm,
            stream,
            fnv1a_bf16(&got_inplace),
            &format!("all_reduce_inplace(rows={rows})"),
        );

        let d_inplace = DevBuf::new(nbytes);
        let anti: Vec<bf16> = (0..elems)
            .map(|i| {
                let mag = ((i % 31) as f32 + 1.0) * 0.0625;
                let signed = if args.tp_rank == 0 {
                    mag
                } else if args.tp_rank == 1 {
                    -mag
                } else {
                    0.0
                };
                bf16::from_f32(signed)
            })
            .collect();
        d_inplace.upload(&anti);
        let g_inplace = GraphExec::capture(stream, || {
            for _ in 0..args.graph_ops {
                comm.all_reduce_inplace(stream.0, d_inplace.ptr, elems, DType::Bf16)
                    .expect("capture all_reduce_inplace");
            }
        });
        let st_inplace = time_graph_op(
            comm,
            stream,
            &g_inplace,
            args.graph_ops,
            args.warmup,
            args.iters,
        );

        let mb_slots = comm.mailbox_send_slots();
        for slot_ptr in mb_slots {
            cuda_ok(
                unsafe {
                    dsv4_comm_memcpy_h2d(slot_ptr.0, local_vals.as_ptr() as *const c_void, nbytes)
                },
                "upload mailbox slot",
            );
        }
        let d_mb_out = DevBuf::new(nbytes);
        let g_mailbox = GraphExec::capture(stream, || {
            for _ in 0..args.graph_ops {
                comm.all_reduce_from_mailbox(stream.0, d_mb_out.ptr, elems, DType::Bf16)
                    .expect("capture all_reduce_from_mailbox");
            }
        });
        let st_mailbox = time_graph_op(
            comm,
            stream,
            &g_mailbox,
            args.graph_ops,
            args.warmup,
            args.iters,
        );
        let got_mb = d_mb_out.download::<bf16>(elems);
        for i in 0..elems {
            let exp = expected_bf16_sum(args.tp_size, i);
            assert_eq!(
                got_mb[i].to_bits(),
                exp.to_bits(),
                "rank {} all_reduce_from_mailbox mismatch at rows={rows} idx={i}",
                args.tp_rank
            );
        }
        verify_cross_rank_hash(
            comm,
            stream,
            fnv1a_bf16(&got_mb),
            &format!("all_reduce_from_mailbox(rows={rows})"),
        );

        if args.tp_rank == 0 {
            println!(
                "{:<6} {:>10} {:>10.2}us {:>10.2}us {:>10.2}us {:>10.2}us {:>10.2}us {:>12} {:>14}",
                rows,
                nbytes,
                st_inplace.p50_us,
                st_inplace.mean_us,
                st_mailbox.p50_us,
                st_mailbox.mean_us,
                st_mailbox.min_us,
                "PASS",
                v8_ref_note(rows)
            );
        }
    }
}

fn bench_allgather(comm: &RoceOneshotComm, stream: &Stream, args: &BenchArgs) {
    if args.tp_rank == 0 {
        println!();
        println!(
            "2. One-Shot AllGather Bytes — V4 Flash [T x {}] BF16 (CUDA Graph)",
            AG_ROW_ELEMS
        );
        println!(
            "{:<6} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}",
            "rows", "send_bytes", "p50", "mean", "p95", "min", "exact"
        );
    }

    for &rows in &BENCH_ROWS {
        let send_bytes = rows * AG_ROW_ELEMS * 2;
        let local_bytes: Vec<u8> = (0..send_bytes)
            .map(|i| (((args.tp_rank + 1) * 53 + (i % 251)) & 0xff) as u8)
            .collect();
        let d_in = DevBuf::new(send_bytes);
        let d_out = DevBuf::new(send_bytes * args.tp_size);
        d_in.upload(&local_bytes);

        let g_ag = GraphExec::capture(stream, || {
            for _ in 0..args.graph_ops {
                comm.all_gather_bytes(stream.0, d_in.ptr, d_out.ptr, send_bytes)
                    .expect("capture all_gather_bytes");
            }
        });
        let st_ag = time_graph_op(comm, stream, &g_ag, args.graph_ops, args.warmup, args.iters);
        let gathered = d_out.download::<u8>(send_bytes * args.tp_size);
        for r in 0..args.tp_size {
            for i in 0..send_bytes {
                let exp = (((r + 1) * 53 + (i % 251)) & 0xff) as u8;
                assert_eq!(
                    gathered[r * send_bytes + i],
                    exp,
                    "rank {} all_gather_bytes mismatch at rows={rows} src_rank={r} byte={i}",
                    args.tp_rank
                );
            }
        }
        if args.tp_rank == 0 {
            println!(
                "{:<6} {:>12} {:>10.2}us {:>10.2}us {:>10.2}us {:>10.2}us {:>12}",
                rows, send_bytes, st_ag.p50_us, st_ag.mean_us, st_ag.p95_us, st_ag.min_us, "PASS"
            );
        }
    }
}

fn bench_greedy_argmax(comm: &RoceOneshotComm, stream: &Stream, args: &BenchArgs) {
    if args.tp_rank == 0 {
        println!();
        println!(
            "3. Rank-Local Greedy Argmax [rows x {}] BF16 -> 8B/row RoCE AG (CUDA Graph)",
            LOCAL_VOCAB
        );
        println!(
            "{:<6} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12}",
            "rows", "wire_bytes", "p50", "mean", "p95", "min", "exact"
        );
    }

    let vocab_offset = args.tp_rank * LOCAL_VOCAB;
    let argmax_ops = (args.graph_ops / 2).max(2) & !1;
    for &rows in &BENCH_ROWS {
        let mut logits = vec![bf16::from_f32(-4.0); rows * LOCAL_VOCAB];
        let mut expected_ids = Vec::with_capacity(rows);
        for r in 0..rows {
            let local_col = (r * 2503 + 77) % LOCAL_VOCAB;
            if r % 3 == 2 {
                logits[r * LOCAL_VOCAB + local_col] = bf16::from_f32(11.5);
                expected_ids.push(local_col as i32);
            } else {
                let win_rank = r % args.tp_size;
                logits[r * LOCAL_VOCAB + local_col] =
                    bf16::from_f32(if args.tp_rank == win_rank { 13.25 } else { 9.0 });
                expected_ids.push((win_rank * LOCAL_VOCAB + local_col) as i32);
            }
        }
        let d_logits = DevBuf::new(logits.len() * 2);
        let d_toks = DevBuf::new(rows * 4);
        d_logits.upload(&logits);

        let g_am = GraphExec::capture(stream, || {
            for _ in 0..argmax_ops {
                comm.greedy_argmax(
                    stream.0,
                    d_logits.ptr,
                    vocab_offset,
                    LOCAL_VOCAB,
                    rows,
                    d_toks.ptr,
                )
                .expect("capture greedy_argmax");
            }
        });
        let st_am = time_graph_op(comm, stream, &g_am, argmax_ops, args.warmup, args.iters);
        let got_ids = d_toks.download::<i32>(rows);
        assert_eq!(
            got_ids, expected_ids,
            "rank {} greedy_argmax mismatch for rows={rows}",
            args.tp_rank
        );
        if args.tp_rank == 0 {
            let wire_bytes = ((rows * 8 + 15) / 16) * 16;
            println!(
                "{:<6} {:>12} {:>10.2}us {:>10.2}us {:>10.2}us {:>10.2}us {:>12}",
                rows, wire_bytes, st_am.p50_us, st_am.mean_us, st_am.p95_us, st_am.min_us, "PASS"
            );
        }
    }
}

fn time_eager_op(
    comm: &RoceOneshotComm,
    stream: &Stream,
    tp_rank: usize,
    label: &str,
    bytes: usize,
    warmup_n: usize,
    iters_n: usize,
    mut run: impl FnMut(),
) {
    let mut ev_start = 0u64;
    let mut ev_stop = 0u64;
    cuda_ok(unsafe { dsv4_comm_event_create_timed(&mut ev_start) }, "event_create");
    cuda_ok(unsafe { dsv4_comm_event_create_timed(&mut ev_stop) }, "event_create");
    let mut samples_ms = Vec::with_capacity(iters_n);
    for it in 0..(warmup_n + iters_n) {
        comm.control_barrier().expect("barrier(prefill_op)");
        cuda_ok(unsafe { dsv4_comm_event_record(ev_start, stream.0 .0) }, "ev_start");
        run();
        cuda_ok(unsafe { dsv4_comm_event_record(ev_stop, stream.0 .0) }, "ev_stop");
        cuda_ok(unsafe { dsv4_comm_event_sync(ev_stop) }, "ev_stop_sync");
        comm.check_health().expect("check_health(prefill_op)");
        let mut ms = 0.0f32;
        cuda_ok(unsafe { dsv4_comm_event_elapsed_ms(ev_start, ev_stop, &mut ms) }, "elapsed");
        if it >= warmup_n {
            samples_ms.push(ms as f64);
        }
    }
    unsafe {
        let _ = dsv4_comm_event_destroy(ev_start);
        let _ = dsv4_comm_event_destroy(ev_stop);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = samples_ms[samples_ms.len() / 2];
    let mean = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
    let min_v = samples_ms[0];
    if tp_rank == 0 {
        println!(
            "{:<24} {:>10} {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.1}ms {:>12}",
            label,
            bytes,
            p50,
            mean,
            min_v,
            p50 * 80.0,
            "PASS"
        );
    }
}

fn bench_prefill_pipelined(comm: &RoceOneshotComm, stream: &Stream, args: &BenchArgs) {
    if args.tp_rank == 0 {
        println!();
        println!("4. Large-Payload Prefill 4-Slot Pipelined Collectives (2 MiB chunked, GPU event timing)");
        println!(
            "{:<24} {:>10} {:>10} {:>10} {:>10} {:>10} {:>12}",
            "op", "bytes", "p50", "mean", "min", "x80_ms", "bit-exact"
        );
    }
    let warmup_n = args.warmup.min(3);
    let iters_n = args.iters.min(11).max(5);

    for &rows in &[512usize, 2048usize] {
        let elems = rows * HIDDEN_SIZE;
        let nbytes = elems * 2;
        let local_vals: Vec<bf16> = (0..elems)
            .map(|i| bf16_rank_val(args.tp_rank, i))
            .collect();
        let d_buf = DevBuf::new(nbytes);
        d_buf.upload(&local_vals);
        comm.control_barrier().expect("barrier(prefill_ar_verify)");
        comm.all_reduce_inplace(stream.0, d_buf.ptr, elems, DType::Bf16)
            .expect("prefill all_reduce_inplace(verify)");
        stream.sync();
        comm.check_health().expect("check_health(prefill_ar)");
        let got = d_buf.download::<bf16>(elems);
        for i in (0..elems).step_by(7) {
            assert_eq!(
                got[i].to_bits(),
                expected_bf16_sum(args.tp_size, i).to_bits(),
                "rank {} prefill AR mismatch rows={rows} idx={i}",
                args.tp_rank
            );
        }
        let d_ptr = d_buf.ptr;
        let label = format!("AR bf16 r={rows}x5120");
        time_eager_op(comm, stream, args.tp_rank, &label, nbytes, warmup_n, iters_n, || {
            comm.all_reduce_inplace(stream.0, d_ptr, elems, DType::Bf16)
                .expect("timed prefill AR");
        });
    }

    let rows = 2048usize;
    let shard_bytes = rows * AG_ROW_ELEMS * 2;
    let local_bytes: Vec<u8> = (0..shard_bytes)
        .map(|i| ((args.tp_rank * 97 + i * 13 + (i >> 11)) & 0xff) as u8)
        .collect();
    let d_in = DevBuf::new(shard_bytes);
    let d_out = DevBuf::new(shard_bytes * args.tp_size);
    d_in.upload(&local_bytes);
    comm.control_barrier().expect("barrier(prefill_ag_verify)");
    comm.all_gather_bytes(stream.0, d_in.ptr, d_out.ptr, shard_bytes)
        .expect("prefill all_gather_bytes(verify)");
    stream.sync();
    comm.check_health().expect("check_health(prefill_ag)");
    let got = d_out.download::<u8>(shard_bytes * args.tp_size);
    for r in 0..args.tp_size {
        for i in (0..shard_bytes).step_by(31) {
            let exp = ((r * 97 + i * 13 + (i >> 11)) & 0xff) as u8;
            assert_eq!(got[r * shard_bytes + i], exp, "V4 Flash AG mismatch r={r} i={i}");
        }
    }
    let in_ptr = d_in.ptr;
    let out_ptr = d_out.ptr;
    time_eager_op(
        comm,
        stream,
        args.tp_rank,
        "AG v4 r=2048x3072",
        shard_bytes,
        warmup_n,
        iters_n,
        || {
            comm.all_gather_bytes(stream.0, in_ptr, out_ptr, shard_bytes)
                .expect("timed prefill AG");
        },
    );
}

fn bench_quiescent_park(comm: &RoceOneshotComm, stream: &Stream, tp_rank: usize) {
    comm.enter_quiescent_park(stream.0)
        .expect("enter_quiescent_park");
    for _ in 0..200 {
        if comm.is_parked() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(comm.is_parked(), "rank {tp_rank} proxy failed to park on futex");
    comm.wake_from_park();
    comm.control_barrier().expect("barrier(final)");

    let st = comm.stats();
    if tp_rank == 0 {
        println!();
        println!(
            "Dual-rail HCA stats (rank 0): ops_posted={} writes_completed={} last_seq={} per_hca_writes={:?} per_hca_bytes={:?}",
            st.ops_posted, st.writes_completed, st.last_seq, st.per_hca_writes, st.per_hca_bytes
        );
        println!("Quiescent futex park/wake: PASS");
    }
}

fn run_rank(args: BenchArgs) {
    let mut cfg = RoceConfig::new(args.tp_size, args.tp_rank, &args.rendezvous);
    cfg.hca_names = args.hcas.clone();
    cfg.gid_index = args.gid_index;
    cfg.proxy_cpu_core = args.proxy_cpu;
    cfg.isolate_proxy_cpu = args.isolate_proxy_cpu;
    cfg.max_bytes = 2 * 1024 * 1024;
    cfg.max_gather_bytes = 2 * 1024 * 1024;
    cfg.bootstrap_timeout = Duration::from_secs(args.bootstrap_timeout_s);

    let init_t0 = Instant::now();
    let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm::new failed");
    let init_ms = init_t0.elapsed().as_secs_f64() * 1000.0;
    let stream = Stream::new();

    if args.tp_rank == 0 {
        println!("=== dsv4-comm Inter-Node Dual-Rail RoCE TP{} Benchmark ===", args.tp_size);
        println!(
            "HCAs={:?} gid_index={} proxy_cpu={} slot_bytes={} init={:.1}ms graph_ops={} warmup={} iters={}",
            comm.hca_names(),
            comm.gid_index(),
            comm.proxy_cpu(),
            comm.slot_bytes(),
            init_ms,
            args.graph_ops,
            args.warmup,
            args.iters,
        );
    }

    bench_allreduce(&comm, &stream, &args);
    bench_allgather(&comm, &stream, &args);
    bench_greedy_argmax(&comm, &stream, &args);
    bench_prefill_pipelined(&comm, &stream, &args);
    bench_quiescent_park(&comm, &stream, args.tp_rank);
}
