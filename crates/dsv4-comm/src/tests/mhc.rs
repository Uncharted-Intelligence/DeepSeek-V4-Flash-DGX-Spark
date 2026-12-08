// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::{free_loopback_addr, DevBuf, OwnedStream, LOOPBACK_LOCK};
use crate::*;
use dsv4_core::{DType, DevicePtr};
use half::bf16;
use std::net::TcpListener;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

#[test]
fn roce_fused_allreduce_mhc_post_collapse_norm_parity_gpu() {
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let addr = free_loopback_addr();
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let barrier = Arc::new(Barrier::new(2));

    const H: usize = FUSED_MHC_HIDDEN; // 5120
    const HC: usize = FUSED_MHC_HC; // 4
    const MAX_ROWS: usize = FUSED_MHC_MAX_ROWS; // 32
    const EPS: f32 = 1e-6;
    let row_cases: [usize; 9] = [1, 2, 4, 6, 8, 12, 16, 24, 32];

    // Shared deterministic inputs across both ranks (only `x_rank` differs by rank).
    let res_in_host: Vec<bf16> = (0..MAX_ROWS * HC * H)
        .map(|i| bf16::from_f32((((i * 23 + 5) % 89) as f32 - 44.0) * 0.03125))
        .collect();
    let norm_w_host: Vec<bf16> = (0..H)
        .map(|i| bf16::from_f32(0.75 + ((i % 29) as f32) * 0.03125))
        .collect();
    let comb_host: Vec<f32> = (0..MAX_ROWS * HC * HC)
        .map(|i| {
            let row_elem = i % (HC * HC);
            let base = if row_elem % (HC + 1) == 0 { 0.55 } else { 0.15 };
            base + ((i % 7) as f32 - 3.0) * 0.01
        })
        .collect();
    let post_host: Vec<f32> = (0..MAX_ROWS * HC)
        .map(|i| 0.25 + ((i % 11) as f32) * 0.05)
        .collect();
    let pre_host: Vec<f32> = (0..MAX_ROWS * HC)
        .map(|i| 0.20 + ((i % 13) as f32) * 0.03)
        .collect();

    fn make_x_rank(rank: usize, rows: usize, salt: usize) -> Vec<bf16> {
        (0..rows * FUSED_MHC_HIDDEN)
            .map(|i| {
                let v = (((i * 17 + rank * 41 + salt * 13 + 3) % 79) as f32 - 39.0) * 0.03125;
                bf16::from_f32(v)
            })
            .collect()
    }

    fn cpu_ref(
        res_in: &[bf16],
        norm_w: &[bf16],
        comb: &[f32],
        post: &[f32],
        pre: &[f32],
        rows: usize,
        salt: usize,
        eps: f32,
    ) -> (Vec<bf16>, Vec<bf16>) {
        const H: usize = FUSED_MHC_HIDDEN;
        const HC: usize = FUSED_MHC_HC;
        let x0 = make_x_rank(0, rows, salt);
        let x1 = make_x_rank(1, rows, salt);
        let mut res_out = vec![bf16::from_f32(0.0); rows * HC * H];
        let mut li_out = vec![bf16::from_f32(0.0); rows * H];
        let mut col_row = vec![bf16::from_f32(0.0); H];
        for t in 0..rows {
            let mut sum_sq = 0.0f32;
            for d in 0..H {
                let x_red = bf16::from_f32(x0[t * H + d].to_f32() + x1[t * H + d].to_f32()).to_f32();
                let mut rv = [0.0f32; HC];
                for i in 0..HC {
                    rv[i] = res_in[(t * HC + i) * H + d].to_f32();
                }
                let mut col = 0.0f32;
                for o in 0..HC {
                    let mut v = post[t * HC + o] * x_red;
                    for i in 0..HC {
                        v = comb[(t * HC + i) * HC + o].mul_add(rv[i], v);
                    }
                    let ob = bf16::from_f32(v);
                    res_out[(t * HC + o) * H + d] = ob;
                    col = pre[t * HC + o].mul_add(ob.to_f32(), col);
                }
                let cb = bf16::from_f32(col);
                col_row[d] = cb;
                let cf = cb.to_f32();
                sum_sq = cf.mul_add(cf, sum_sq);
            }
            let scale = 1.0f32 / (sum_sq / (H as f32) + eps).sqrt();
            for d in 0..H {
                li_out[t * H + d] =
                    bf16::from_f32(col_row[d].to_f32() * scale * norm_w[d].to_f32());
            }
        }
        (res_out, li_out)
    }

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

    let res_in_arc = Arc::new(res_in_host);
    let norm_w_arc = Arc::new(norm_w_host);
    let comb_arc = Arc::new(comb_host);
    let post_arc = Arc::new(post_host);
    let pre_arc = Arc::new(pre_host);

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_arc);
        let norm_w_c = Arc::clone(&norm_w_arc);
        let comb_c = Arc::clone(&comb_arc);
        let post_c = Arc::clone(&post_arc);
        let pre_c = Arc::clone(&pre_arc);
        handles.push(thread::spawn(move || -> (Vec<u16>, Vec<u16>) {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = MAX_ROWS * H * 2;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm fused mHC init");
            let stream = OwnedStream::new();

            let d_x = DevBuf::new(MAX_ROWS * H * 2);
            let d_res_in = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_comb = DevBuf::new(MAX_ROWS * HC * HC * 4);
            let d_post = DevBuf::new(MAX_ROWS * HC * 4);
            let d_pre = DevBuf::new(MAX_ROWS * HC * 4);
            let d_norm_w = DevBuf::new(H * 2);
            let d_res_out = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_li_out = DevBuf::new(MAX_ROWS * H * 2);

            d_res_in.upload(&res_in_c);
            d_comb.upload(&comb_c);
            d_post.upload(&post_c);
            d_pre.upload(&pre_c);
            d_norm_w.upload(&norm_w_c);

            // 1. Eager sweep across all 9 row counts (`1, 2, 4, 6, 8, 12, 16, 24, 32`).
            for (case_idx, &rows) in row_cases.iter().enumerate() {
                let x_host = make_x_rank(rank, rows, case_idx);
                d_x.upload(&x_host);
                let args = AllReduceMhcArgs {
                    x_bf16: d_x.ptr,
                    residual_bf16: d_res_in.ptr,
                    comb_f32: d_comb.ptr,
                    post_f32: d_post.ptr,
                    pre_f32: d_pre.ptr,
                    norm_w_bf16: d_norm_w.ptr,
                    residual_out_bf16: d_res_out.ptr,
                    layer_input_bf16: d_li_out.ptr,
                    rows,
                    hidden: H,
                    hc_mult: HC,
                    eps: EPS,
                };
                barrier_c.wait();
                comm.all_reduce_mhc_post_collapse_norm_impl(stream.0, &args)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();

                let got_res = d_res_out.download::<bf16>(rows * HC * H);
                let got_li = d_li_out.download::<bf16>(rows * H);
                let (exp_res, exp_li) =
                    cpu_ref(&res_in_c, &norm_w_c, &comb_c, &post_c, &pre_c, rows, case_idx, EPS);
                for i in 0..rows * HC * H {
                    assert_eq!(
                        got_res[i].to_bits(),
                        exp_res[i].to_bits(),
                        "rank {rank} rows={rows} residual_out mismatch at {i}: got={} exp={}",
                        got_res[i].to_f32(),
                        exp_res[i].to_f32()
                    );
                }
                for i in 0..rows * H {
                    let ulp = bf16_ulp(got_li[i], exp_li[i]);
                    assert!(
                        ulp <= 1,
                        "rank {rank} rows={rows} layer_input mismatch at {i}: got={} exp={} ulp={ulp}",
                        got_li[i].to_f32(),
                        exp_li[i].to_f32()
                    );
                }
            }

            // 2. CUDA Graph capture + 4x replay on non-power-of-two `rows = 6`!
            let g_rows = 6usize;
            let g_args = AllReduceMhcArgs {
                x_bf16: d_x.ptr,
                residual_bf16: d_res_in.ptr,
                comb_f32: d_comb.ptr,
                post_f32: d_post.ptr,
                pre_f32: d_pre.ptr,
                norm_w_bf16: d_norm_w.ptr,
                residual_out_bf16: d_res_out.ptr,
                layer_input_bf16: d_li_out.ptr,
                rows: g_rows,
                hidden: H,
                hc_mult: HC,
                eps: EPS,
            };
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "fused_mhc_graph_begin",
            )
            .unwrap();
            comm.all_reduce_mhc_post_collapse_norm_impl(stream.0, &g_args)
                .unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec) },
                "fused_mhc_graph_end",
            )
            .unwrap();

            let mut final_res_bits = Vec::new();
            let mut final_li_bits = Vec::new();
            for rep in 1..=4usize {
                let x_host = make_x_rank(rank, g_rows, 100 + rep);
                d_x.upload(&x_host);
                barrier_c.wait();
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                    "fused_mhc_graph_launch",
                )
                .unwrap();
                stream.sync();
                comm.check_health().unwrap();

                let got_res = d_res_out.download::<bf16>(g_rows * HC * H);
                let got_li = d_li_out.download::<bf16>(g_rows * H);
                let (exp_res, exp_li) =
                    cpu_ref(&res_in_c, &norm_w_c, &comb_c, &post_c, &pre_c, g_rows, 100 + rep, EPS);
                for i in 0..g_rows * HC * H {
                    assert_eq!(got_res[i].to_bits(), exp_res[i].to_bits());
                }
                for i in 0..g_rows * H {
                    assert!(bf16_ulp(got_li[i], exp_li[i]) <= 1);
                }
                if rep == 4 {
                    final_res_bits = got_res.iter().map(|v| v.to_bits()).collect();
                    final_li_bits = got_li.iter().map(|v| v.to_bits()).collect();
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "fused_mhc_graph_destroy",
            )
            .unwrap();

            // 3. Seamless epoch interop with regular `all_reduce_inplace` after fused graph replays.
            let d_ar = DevBuf::new(64);
            let ar_vals: Vec<f32> = (0..16)
                .map(|i| (rank as f32 + 1.0) * (i as f32 + 1.5))
                .collect();
            d_ar.upload(&ar_vals);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar.ptr, 16, DType::F32)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ar_out = d_ar.download::<f32>(16);
            for i in 0..16 {
                assert!((ar_out[i] - 3.0 * (i as f32 + 1.5)).abs() < 1e-5);
            }

            // Exact proxy op count: 9 eager + 4 graph replays + 1 trailing AR = 14 ops.
            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= 14 {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(comm.stats().ops_posted, 14);
            (final_res_bits, final_li_bits)
        }));
    }

    let r0 = handles.remove(0).join().expect("rank 0 panicked");
    let r1 = handles.remove(0).join().expect("rank 1 panicked");
    // Both ranks MUST produce 100% bit-identical outputs across TP=2.
    assert_eq!(r0.0, r1.0, "rank 0 vs rank 1 residual_out bits diverged");
    assert_eq!(r0.1, r1.1, "rank 0 vs rank 1 layer_input bits diverged");
}


#[test]
fn roce_fused_allreduce_mhc_piggyback_parity_gpu() {
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let Ok(hcas) = discover_hcas(&[]) else {
        return;
    };
    if hcas.is_empty() {
        return;
    }
    let addr = free_loopback_addr();
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let barrier = Arc::new(Barrier::new(2));

    const H: usize = FUSED_MHC_HIDDEN; // 5120
    const HC: usize = FUSED_MHC_HC; // 4
    const MAX_ROWS: usize = FUSED_MHC_MAX_ROWS; // 32
    const PART_STRIDE: usize = FUSED_MHC_PART_STRIDE; // 28
    const EPS: f32 = 1e-6;
    const HC_EPS: f32 = 1e-6;
    const HC_POST_ALPHA: f32 = 2.0;
    const SINKHORN_ITERS: usize = 20;
    let row_cases: [usize; 9] = [1, 2, 4, 6, 8, 12, 16, 24, 32];

    let res_in_host: Vec<bf16> = (0..MAX_ROWS * HC * H)
        .map(|i| bf16::from_f32((((i * 23 + 5) % 89) as f32 - 44.0) * 0.03125))
        .collect();
    let norm_w_host: Vec<bf16> = (0..H)
        .map(|i| bf16::from_f32(0.75 + ((i % 29) as f32) * 0.03125))
        .collect();
    let hc_scale_host: Vec<f32> = vec![0.13, 0.15, 0.11];
    let hc_base_host: Vec<f32> = (0..24)
        .map(|i| ((i * 7 + 3) % 19) as f32 * 0.04 - 0.36)
        .collect();

    fn make_x_rank(rank: usize, rows: usize, salt: usize) -> Vec<bf16> {
        (0..rows * FUSED_MHC_HIDDEN)
            .map(|i| {
                let v = (((i * 17 + rank * 41 + salt * 13 + 3) % 79) as f32 - 39.0) * 0.03125;
                bf16::from_f32(v)
            })
            .collect()
    }

    fn make_part_rank(rank: usize, rows: usize, salt: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * FUSED_MHC_PART_STRIDE];
        for t in 0..rows {
            for m in 0..24 {
                let v = (((t * 31 + m * 17 + rank * 13 + salt * 7 + 1) % 67) as f32 - 33.0)
                    * 0.125;
                out[t * FUSED_MHC_PART_STRIDE + m] = v;
            }
            // Positive partial sum-of-squares over 2*H elements.
            out[t * FUSED_MHC_PART_STRIDE + 24] =
                3500.0 + ((t * 19 + rank * 29 + salt * 11) % 500) as f32;
        }
        out
    }

    fn cpu_sinkhorn_and_mhc_ref(
        res_in: &[bf16],
        norm_w: &[bf16],
        hc_scale: &[f32],
        hc_base: &[f32],
        rows: usize,
        salt: usize,
    ) -> (Vec<bf16>, Vec<bf16>) {
        const H: usize = FUSED_MHC_HIDDEN;
        const HC: usize = FUSED_MHC_HC;
        let x0 = make_x_rank(0, rows, salt);
        let x1 = make_x_rank(1, rows, salt);
        let p0 = make_part_rank(0, rows, salt);
        let p1 = make_part_rank(1, rows, salt);
        let mut pre = vec![0.0f32; rows * HC];
        let mut post = vec![0.0f32; rows * HC];
        let mut comb = vec![0.0f32; rows * HC * HC];
        let full_d = (HC * H) as f32;
        for t in 0..rows {
            let mut mix = [0.0f32; 25];
            for c in 0..25 {
                mix[c] = p0[t * PART_STRIDE + c] + p1[t * PART_STRIDE + c];
            }
            let rms = 1.0f32 / (mix[24] / full_d + EPS).sqrt();
            for j in 0..HC {
                let vp = (mix[j] * rms) * hc_scale[0] + hc_base[j];
                pre[t * HC + j] = (1.0f32 / (1.0f32 + (-vp).exp())) + HC_EPS;
                let vq = (mix[HC + j] * rms) * hc_scale[1] + hc_base[HC + j];
                post[t * HC + j] = (1.0f32 / (1.0f32 + (-vq).exp())) * HC_POST_ALPHA;
            }
            let mut cm = [0.0f32; 16];
            for r in 0..HC {
                let mut rmax = f32::NEG_INFINITY;
                for c in 0..HC {
                    let idx = r * HC + c;
                    let v = (mix[8 + idx] * rms) * hc_scale[2] + hc_base[8 + idx];
                    cm[idx] = v;
                    if v > rmax {
                        rmax = v;
                    }
                }
                let mut rsum = 0.0f32;
                for c in 0..HC {
                    let e = (cm[r * HC + c] - rmax).exp();
                    cm[r * HC + c] = e;
                    rsum += e;
                }
                for c in 0..HC {
                    cm[r * HC + c] = cm[r * HC + c] / rsum + HC_EPS;
                }
            }
            for c in 0..HC {
                let csum: f32 = (0..HC).map(|r| cm[r * HC + c]).sum();
                let inv = 1.0f32 / (csum + HC_EPS);
                for r in 0..HC {
                    cm[r * HC + c] *= inv;
                }
            }
            for _ in 1..SINKHORN_ITERS {
                for r in 0..HC {
                    let rsum: f32 = (0..HC).map(|c| cm[r * HC + c]).sum();
                    let inv = 1.0f32 / (rsum + HC_EPS);
                    for c in 0..HC {
                        cm[r * HC + c] *= inv;
                    }
                }
                for c in 0..HC {
                    let csum: f32 = (0..HC).map(|r| cm[r * HC + c]).sum();
                    let inv = 1.0f32 / (csum + HC_EPS);
                    for r in 0..HC {
                        cm[r * HC + c] *= inv;
                    }
                }
            }
            comb[t * 16..(t + 1) * 16].copy_from_slice(&cm);
        }
        let mut res_out = vec![bf16::from_f32(0.0); rows * HC * H];
        let mut li_out = vec![bf16::from_f32(0.0); rows * H];
        let mut col_row = vec![bf16::from_f32(0.0); H];
        for t in 0..rows {
            let mut sum_sq = 0.0f32;
            for d in 0..H {
                let x_red =
                    bf16::from_f32(x0[t * H + d].to_f32() + x1[t * H + d].to_f32()).to_f32();
                let mut rv = [0.0f32; HC];
                for i in 0..HC {
                    rv[i] = res_in[(t * HC + i) * H + d].to_f32();
                }
                let mut col = 0.0f32;
                for o in 0..HC {
                    let mut v = post[t * HC + o] * x_red;
                    for i in 0..HC {
                        v = comb[(t * HC + i) * HC + o].mul_add(rv[i], v);
                    }
                    let ob = bf16::from_f32(v);
                    res_out[(t * HC + o) * H + d] = ob;
                    col = pre[t * HC + o].mul_add(ob.to_f32(), col);
                }
                let cb = bf16::from_f32(col);
                col_row[d] = cb;
                let cf = cb.to_f32();
                sum_sq = cf.mul_add(cf, sum_sq);
            }
            let scale = 1.0f32 / (sum_sq / (H as f32) + EPS).sqrt();
            for d in 0..H {
                li_out[t * H + d] =
                    bf16::from_f32(col_row[d].to_f32() * scale * norm_w[d].to_f32());
            }
        }
        (res_out, li_out)
    }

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

    let res_in_arc = Arc::new(res_in_host);
    let norm_w_arc = Arc::new(norm_w_host);
    let scale_arc = Arc::new(hc_scale_host);
    let base_arc = Arc::new(hc_base_host);

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_arc);
        let norm_w_c = Arc::clone(&norm_w_arc);
        let scale_c = Arc::clone(&scale_arc);
        let base_c = Arc::clone(&base_arc);
        handles.push(thread::spawn(move || -> (Vec<u16>, Vec<u16>) {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = MAX_ROWS * (H * 2 + FUSED_MHC_PART_BYTES_PER_ROW);
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm =
                RoceOneshotComm::new(&cfg).expect("RoceOneshotComm piggyback mHC init");
            assert!(comm.supports_fused_all_reduce_mhc_piggyback_impl(6, H, HC));
            let stream = OwnedStream::new();

            let d_x = DevBuf::new(MAX_ROWS * H * 2);
            let d_res_in = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_part = DevBuf::new(MAX_ROWS * PART_STRIDE * 4);
            let d_scale = DevBuf::new(3 * 4);
            let d_base = DevBuf::new(24 * 4);
            let d_norm_w = DevBuf::new(H * 2);
            let d_res_out = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_li_out = DevBuf::new(MAX_ROWS * H * 2);

            d_res_in.upload(&res_in_c);
            d_scale.upload(&scale_c);
            d_base.upload(&base_c);
            d_norm_w.upload(&norm_w_c);

            // 1. Eager sweep across all 9 decode row counts (`1..=32`).
            for (case_idx, &rows) in row_cases.iter().enumerate() {
                let x_host = make_x_rank(rank, rows, case_idx);
                let part_host = make_part_rank(rank, rows, case_idx);
                d_x.upload(&x_host);
                d_part.upload(&part_host);
                let args = AllReduceMhcPiggybackArgs {
                    x_bf16: d_x.ptr,
                    residual_bf16: d_res_in.ptr,
                    mhc_part_f32: d_part.ptr,
                    hc_scale_f32: d_scale.ptr,
                    hc_base_f32: d_base.ptr,
                    norm_w_bf16: d_norm_w.ptr,
                    residual_out_bf16: d_res_out.ptr,
                    layer_input_bf16: d_li_out.ptr,
                    rows,
                    hidden: H,
                    hc_mult: HC,
                    eps: EPS,
                    rms_eps: EPS,
                    hc_eps: HC_EPS,
                    hc_post_alpha: HC_POST_ALPHA,
                    sinkhorn_iters: SINKHORN_ITERS,
                };
                barrier_c.wait();
                comm.all_reduce_mhc_piggyback_post_collapse_norm_impl(stream.0, &args)
                    .unwrap();
                stream.sync();
                comm.check_health().unwrap();

                let got_res = d_res_out.download::<bf16>(rows * HC * H);
                let got_li = d_li_out.download::<bf16>(rows * H);
                let (exp_res, exp_li) = cpu_sinkhorn_and_mhc_ref(
                    &res_in_c, &norm_w_c, &scale_c, &base_c, rows, case_idx,
                );
                for i in 0..rows * HC * H {
                    let ulp = bf16_ulp(got_res[i], exp_res[i]);
                    let abs_err = (got_res[i].to_f32() - exp_res[i].to_f32()).abs();
                    assert!(
                        ulp <= 1 || abs_err <= 1e-4,
                        "rank {rank} rows={rows} piggyback residual_out[{i}] got={} exp={} abs={abs_err:.3e} ulp={ulp}",
                        got_res[i].to_f32(),
                        exp_res[i].to_f32()
                    );
                }
                for i in 0..rows * H {
                    let ulp = bf16_ulp(got_li[i], exp_li[i]);
                    let abs_err = (got_li[i].to_f32() - exp_li[i].to_f32()).abs();
                    assert!(
                        ulp <= 2 || abs_err <= 1e-3,
                        "rank {rank} rows={rows} piggyback layer_input[{i}] got={} exp={} abs={abs_err:.3e} ulp={ulp}",
                        got_li[i].to_f32(),
                        exp_li[i].to_f32()
                    );
                }
            }

            // 2. CUDA Graph capture + 4x replay on `rows = 6`.
            let g_rows = 6usize;
            let g_args = AllReduceMhcPiggybackArgs {
                x_bf16: d_x.ptr,
                residual_bf16: d_res_in.ptr,
                mhc_part_f32: d_part.ptr,
                hc_scale_f32: d_scale.ptr,
                hc_base_f32: d_base.ptr,
                norm_w_bf16: d_norm_w.ptr,
                residual_out_bf16: d_res_out.ptr,
                layer_input_bf16: d_li_out.ptr,
                rows: g_rows,
                hidden: H,
                hc_mult: HC,
                eps: EPS,
                rms_eps: EPS,
                hc_eps: HC_EPS,
                hc_post_alpha: HC_POST_ALPHA,
                sinkhorn_iters: SINKHORN_ITERS,
            };
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "piggyback_mhc_graph_begin",
            )
            .unwrap();
            comm.all_reduce_mhc_piggyback_post_collapse_norm_impl(stream.0, &g_args)
                .unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec) },
                "piggyback_mhc_graph_end",
            )
            .unwrap();

            let mut final_res_bits = Vec::new();
            let mut final_li_bits = Vec::new();
            for rep in 1..=4usize {
                let x_host = make_x_rank(rank, g_rows, 200 + rep);
                let part_host = make_part_rank(rank, g_rows, 200 + rep);
                d_x.upload(&x_host);
                d_part.upload(&part_host);
                barrier_c.wait();
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                    "piggyback_mhc_graph_launch",
                )
                .unwrap();
                stream.sync();
                comm.check_health().unwrap();

                let got_res = d_res_out.download::<bf16>(g_rows * HC * H);
                let got_li = d_li_out.download::<bf16>(g_rows * H);
                let (exp_res, exp_li) = cpu_sinkhorn_and_mhc_ref(
                    &res_in_c,
                    &norm_w_c,
                    &scale_c,
                    &base_c,
                    g_rows,
                    200 + rep,
                );
                for i in 0..g_rows * HC * H {
                    let ulp = bf16_ulp(got_res[i], exp_res[i]);
                    let abs_err = (got_res[i].to_f32() - exp_res[i].to_f32()).abs();
                    assert!(ulp <= 1 || abs_err <= 1e-4);
                }
                for i in 0..g_rows * H {
                    let ulp = bf16_ulp(got_li[i], exp_li[i]);
                    let abs_err = (got_li[i].to_f32() - exp_li[i].to_f32()).abs();
                    assert!(ulp <= 2 || abs_err <= 1e-3);
                }
                if rep == 4 {
                    final_res_bits = got_res.iter().map(|v| v.to_bits()).collect();
                    final_li_bits = got_li.iter().map(|v| v.to_bits()).collect();
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "piggyback_mhc_graph_destroy",
            )
            .unwrap();

            // 3. Epoch interop with standalone `all_reduce_inplace` after piggyback graph replays.
            let d_ar = DevBuf::new(64);
            let ar_vals: Vec<f32> = (0..16)
                .map(|i| (rank as f32 + 1.0) * (i as f32 + 2.5))
                .collect();
            d_ar.upload(&ar_vals);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar.ptr, 16, DType::F32)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ar_out = d_ar.download::<f32>(16);
            for i in 0..16 {
                assert!((ar_out[i] - 3.0 * (i as f32 + 2.5)).abs() < 1e-5);
            }

            // Exact proxy op count: 9 eager + 4 graph replays + 1 trailing AR = 14 ops (ZERO extra RoCE calls!).
            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= 14 {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(comm.stats().ops_posted, 14);
            (final_res_bits, final_li_bits)
        }));
    }

    let r0 = handles.remove(0).join().expect("rank 0 panicked");
    let r1 = handles.remove(0).join().expect("rank 1 panicked");
    assert_eq!(r0.0, r1.0, "rank 0 vs rank 1 piggyback residual_out bits diverged");
    assert_eq!(r0.1, r1.1, "rank 0 vs rank 1 piggyback layer_input bits diverged");
}

/// Verifies W4-P1 single-launch 4-slot 2-in-flight pipelined prefill RoCE BF16 all-reduce +
/// mHC post+collapse+RMSNorm across all 3 modes:
/// - `MIX_MODE=1` (replicated `[24, 4*H]` + Sinkhorn, `rows = 37, 192, 205, 512, 777` 4-slot wrap)
/// - `MIX_MODE=0` (`hc_fn = NULL`, L39 exit, `rows = 512`)
/// - `MIX_MODE=2` (`fn_tp_sharded = true`, half-width `[24, 2*H]` -> `[rows, 28]` FP32 partials +
///   F32 AR -> exact Sinkhorn parity vs replicated reference, `rows = 37, 512, 777`)
/// plus trailing standalone `all_reduce_inplace` epoch handoff and `0`-ULP Rank 0 == Rank 1.
#[test]
fn roce_pipelined_allreduce_mhc_prefill_parity_gpu() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut integrated = 0i32;
    if unsafe { ffi::dsv4_comm_is_integrated_gpu(&mut integrated) } != 0 || integrated == 0 {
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

    const H: usize = FUSED_MHC_HIDDEN;
    const HC: usize = FUSED_MHC_HC;
    const D: usize = HC * H;
    const D_HALF: usize = 2 * H;
    const PART_STRIDE: usize = FUSED_MHC_PART_STRIDE; // 28
    const MAX_ROWS: usize = 777; // 5 chunks of 192 -> full 4-slot wraparound
    const RMS_EPS: f32 = 1e-6;
    const HC_EPS: f32 = 1e-6;
    const HC_POST_ALPHA: f32 = 2.0;
    const SINKHORN_ITERS: usize = 20;

    let res_in_host: Vec<bf16> = (0..MAX_ROWS * HC * H)
        .map(|i| bf16::from_f32((((i * 29 + 11) % 79) as f32 - 39.0) * 0.03125))
        .collect();
    let norm_w_host: Vec<bf16> = (0..H)
        .map(|i| bf16::from_f32(0.75 + ((i % 23) as f32) * 0.03125))
        .collect();
    let comb_host: Vec<f32> = (0..MAX_ROWS * HC * HC)
        .map(|i| {
            let k = i % (HC * HC);
            let diag = if k % (HC + 1) == 0 { 0.58 } else { 0.14 };
            diag + ((i % 7) as f32 - 3.0) * 0.012
        })
        .collect();
    let post_host: Vec<f32> = (0..MAX_ROWS * HC)
        .map(|i| 0.30 + ((i % 9) as f32) * 0.04)
        .collect();
    let pre_host: Vec<f32> = (0..MAX_ROWS * HC)
        .map(|i| 0.18 + ((i % 11) as f32) * 0.035)
        .collect();
    let hc_fn_host: Vec<f32> = (0..24 * D)
        .map(|i| ((((i * 17 + 5) % 41) as f32) - 20.0) * 0.0025)
        .collect();
    let hc_scale_host = vec![0.12f32, 0.15, 0.09];
    let hc_base_host: Vec<f32> = (0..24).map(|i| ((i as f32) - 11.5) * 0.04).collect();

    // Slice replicated `[24, 4*H]` `hc_fn` into TP=2 half-width shards `[24, 2*H]`.
    let make_fn_shard = |rank: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; 24 * D_HALF];
        let col_off = rank * D_HALF;
        for r in 0..24 {
            out[r * D_HALF..(r + 1) * D_HALF]
                .copy_from_slice(&hc_fn_host[r * D + col_off..r * D + col_off + D_HALF]);
        }
        out
    };
    let fn_shards = [Arc::new(make_fn_shard(0)), Arc::new(make_fn_shard(1))];

    fn make_x_rank(rank: usize, rows: usize, seed: usize) -> Vec<bf16> {
        (0..rows * H)
            .map(|i| {
                let v = (((i * 23 + rank * 41 + seed * 17 + 7) % 67) as f32 - 33.0) * 0.03125;
                bf16::from_f32(v)
            })
            .collect()
    }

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

    fn sinkhorn_cpu(
        row_mix: &[f32],
        hc_scale: &[f32],
        hc_base: &[f32],
    ) -> ([f32; 4], [f32; 4], [f32; 16]) {
        let rms = (row_mix[24] as f64 / (D as f64) + RMS_EPS as f64).sqrt().recip();
        let mut pre_o = [0.0f32; 4];
        let mut post_o = [0.0f32; 4];
        for j in 0..4 {
            let vp = (row_mix[j] as f64 * rms) * (hc_scale[0] as f64)
                + (hc_base[j] as f64);
            pre_o[j] = ((1.0 / (1.0 + (-vp).exp())) + HC_EPS as f64) as f32;
            let vq = (row_mix[4 + j] as f64 * rms) * (hc_scale[1] as f64)
                + (hc_base[4 + j] as f64);
            post_o[j] = ((1.0 / (1.0 + (-vq).exp())) * HC_POST_ALPHA as f64) as f32;
        }
        let mut m = [0.0f64; 16];
        for idx in 0..16 {
            m[idx] = (row_mix[8 + idx] as f64 * rms) * (hc_scale[2] as f64)
                + (hc_base[8 + idx] as f64);
        }
        for rr in 0..4 {
            let rmax = m[rr * 4..rr * 4 + 4]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut rsum = 0.0f64;
            for cc in 0..4 {
                m[rr * 4 + cc] = (m[rr * 4 + cc] - rmax).exp();
                rsum += m[rr * 4 + cc];
            }
            for cc in 0..4 {
                m[rr * 4 + cc] = m[rr * 4 + cc] / rsum + HC_EPS as f64;
            }
        }
        for cc in 0..4 {
            let mut csum = 0.0f64;
            for rr in 0..4 {
                csum += m[rr * 4 + cc];
            }
            for rr in 0..4 {
                m[rr * 4 + cc] /= csum + HC_EPS as f64;
            }
        }
        for _ in 1..SINKHORN_ITERS {
            for rr in 0..4 {
                let mut rs = 0.0f64;
                for cc in 0..4 {
                    rs += m[rr * 4 + cc];
                }
                for cc in 0..4 {
                    m[rr * 4 + cc] /= rs + HC_EPS as f64;
                }
            }
            for cc in 0..4 {
                let mut cs = 0.0f64;
                for rr in 0..4 {
                    cs += m[rr * 4 + cc];
                }
                for rr in 0..4 {
                    m[rr * 4 + cc] /= cs + HC_EPS as f64;
                }
            }
        }
        let mut comb_o = [0.0f32; 16];
        for idx in 0..16 {
            comb_o[idx] = m[idx] as f32;
        }
        (pre_o, post_o, comb_o)
    }

    let compute_expected = |rows: usize,
                            seed: usize,
                            sample_rows: &[usize]|
     -> Vec<(usize, Vec<bf16>, Vec<bf16>, [f32; 4], [f32; 4], [f32; 16])> {
        let x0 = make_x_rank(0, rows, seed);
        let x1 = make_x_rank(1, rows, seed);
        let mut out = Vec::with_capacity(sample_rows.len());
        for &t in sample_rows {
            let mut res_row = vec![bf16::ZERO; HC * H];
            let mut col_row = vec![bf16::ZERO; H];
            let mut col_sq = 0.0f64;
            let mut res_sq = 0.0f64;
            for c in 0..H {
                let xa = bf16::from_f32(x0[t * H + c].to_f32() + x1[t * H + c].to_f32()).to_f32();
                let mut cval = 0.0f32;
                for o in 0..HC {
                    let mut v = post_host[t * HC + o] * xa;
                    for i in 0..HC {
                        let r_val = res_in_host[(t * HC + i) * H + c].to_f32();
                        v = comb_host[(t * HC + i) * HC + o].mul_add(r_val, v);
                    }
                    let ob = bf16::from_f32(v);
                    res_row[o * H + c] = ob;
                    let of = ob.to_f32();
                    cval = pre_host[t * HC + o].mul_add(of, cval);
                    res_sq += (of as f64) * (of as f64);
                }
                let cb = bf16::from_f32(cval);
                col_row[c] = cb;
                let cf = cb.to_f32() as f64;
                col_sq += cf * cf;
            }
            let scale = (col_sq / (H as f64) + RMS_EPS as f64).sqrt().recip() as f32;
            let li_row: Vec<bf16> = (0..H)
                .map(|c| bf16::from_f32(col_row[c].to_f32() * scale * norm_w_host[c].to_f32()))
                .collect();

            let mut row_mix = [0.0f32; 25];
            for m in 0..24 {
                let mut dot = 0.0f64;
                for d in 0..D {
                    dot += (res_row[d].to_f32() as f64) * (hc_fn_host[m * D + d] as f64);
                }
                row_mix[m] = dot as f32;
            }
            row_mix[24] = res_sq as f32;
            let (pre_o, post_o, comb_o) = sinkhorn_cpu(&row_mix, &hc_scale_host, &hc_base_host);
            out.push((t, res_row, li_row, pre_o, post_o, comb_o));
        }
        out
    };

    // (rows, mix_mode: 0=none, 1=replicated, 2=tp2_sharded)
    let cases: &[(usize, u8)] = &[
        (37, 1),
        (37, 2),
        (192, 1),
        (205, 1),
        (512, 1),
        (512, 0),
        (512, 2),
        (777, 1),
        (777, 2),
    ];
    let expected_all: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(ci, &(rows, _))| {
            let mut sample = vec![0usize, rows / 3, rows / 2, rows - 1];
            if rows > 192 {
                sample.push(191);
                sample.push(192);
            }
            if rows > 576 {
                sample.push(575);
                sample.push(576);
            }
            sample.sort_unstable();
            sample.dedup();
            compute_expected(rows, ci, &sample)
        })
        .collect();

    let res_in_arc = Arc::new(res_in_host);
    let norm_w_arc = Arc::new(norm_w_host);
    let comb_arc = Arc::new(comb_host);
    let post_arc = Arc::new(post_host);
    let pre_arc = Arc::new(pre_host);
    let hc_fn_arc = Arc::new(hc_fn_host);
    let hc_scale_arc = Arc::new(hc_scale_host);
    let hc_base_arc = Arc::new(hc_base_host);
    let expected_arc = Arc::new(expected_all);
    let barrier = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let res_in_c = Arc::clone(&res_in_arc);
        let norm_w_c = Arc::clone(&norm_w_arc);
        let comb_c = Arc::clone(&comb_arc);
        let post_c = Arc::clone(&post_arc);
        let pre_c = Arc::clone(&pre_arc);
        let hc_fn_c = Arc::clone(&hc_fn_arc);
        let hc_fn_shard_c = Arc::clone(&fn_shards[rank]);
        let hc_scale_c = Arc::clone(&hc_scale_arc);
        let hc_base_c = Arc::clone(&hc_base_arc);
        let expected_c = Arc::clone(&expected_arc);

        handles.push(thread::spawn(move || -> (Vec<u16>, Vec<u16>, Vec<u32>, Vec<u32>) {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = DEFAULT_MAX_SLOT_BYTES;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm prefill mHC init");
            assert!(comm.supports_fused_prefill_all_reduce_mhc(512, H, HC));
            assert!(!comm.supports_fused_prefill_all_reduce_mhc(32, H, HC));
            let stream = OwnedStream::new();

            let d_x = DevBuf::new(MAX_ROWS * H * 2);
            let d_res_in = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_comb = DevBuf::new(MAX_ROWS * HC * HC * 4);
            let d_post = DevBuf::new(MAX_ROWS * HC * 4);
            let d_pre = DevBuf::new(MAX_ROWS * HC * 4);
            let d_norm_w = DevBuf::new(H * 2);
            let d_res_out = DevBuf::new(MAX_ROWS * HC * H * 2);
            let d_li = DevBuf::new(MAX_ROWS * H * 2);
            let d_hc_fn = DevBuf::new(24 * D * 4);
            let d_hc_fn_shard = DevBuf::new(24 * D_HALF * 4);
            let d_hc_scale = DevBuf::new(3 * 4);
            let d_hc_base = DevBuf::new(24 * 4);
            let d_out_pre = DevBuf::new(MAX_ROWS * HC * 4);
            let d_out_post = DevBuf::new(MAX_ROWS * HC * 4);
            let d_out_comb = DevBuf::new(MAX_ROWS * HC * HC * 4);
            let d_mhc_part = DevBuf::new(MAX_ROWS * PART_STRIDE * 4);

            d_res_in.upload(&res_in_c);
            d_comb.upload(&comb_c);
            d_post.upload(&post_c);
            d_pre.upload(&pre_c);
            d_norm_w.upload(&norm_w_c);
            d_hc_fn.upload(&hc_fn_c);
            d_hc_fn_shard.upload(&hc_fn_shard_c);
            d_hc_scale.upload(&hc_scale_c);
            d_hc_base.upload(&hc_base_c);

            let mut final_res_bits = Vec::new();
            let mut final_li_bits = Vec::new();
            let mut final_comb_bits = Vec::new();
            let mut final_part_bits = Vec::new();
            let mut expected_ops = 0u64;

            for (ci, &(rows, mode)) in cases.iter().enumerate() {
                let x_host = make_x_rank(rank, rows, ci);
                d_x.upload(&x_host);

                let args = AllReduceMhcPrefillArgs {
                    x_bf16: d_x.ptr,
                    residual_bf16: d_res_in.ptr,
                    comb_f32: d_comb.ptr,
                    post_f32: d_post.ptr,
                    pre_f32: d_pre.ptr,
                    norm_w_bf16: d_norm_w.ptr,
                    residual_out_bf16: d_res_out.ptr,
                    layer_input_bf16: d_li.ptr,
                    hc_fn_f32: match mode {
                        0 => DevicePtr::NULL,
                        1 => d_hc_fn.ptr,
                        _ => d_hc_fn_shard.ptr,
                    },
                    hc_scale_f32: if mode == 1 { d_hc_scale.ptr } else { DevicePtr::NULL },
                    hc_base_f32: if mode == 1 { d_hc_base.ptr } else { DevicePtr::NULL },
                    out_pre_f32: if mode == 1 { d_out_pre.ptr } else { DevicePtr::NULL },
                    out_post_f32: if mode == 1 { d_out_post.ptr } else { DevicePtr::NULL },
                    out_comb_f32: if mode == 1 { d_out_comb.ptr } else { DevicePtr::NULL },
                    out_mhc_part_f32: if mode == 2 { d_mhc_part.ptr } else { DevicePtr::NULL },
                    fn_tp_sharded: mode == 2,
                    rows,
                    hidden: H,
                    hc_mult: HC,
                    rms_eps: RMS_EPS,
                    hc_eps: HC_EPS,
                    hc_post_alpha: HC_POST_ALPHA,
                    sinkhorn_iters: SINKHORN_ITERS,
                };

                barrier_c.wait();
                comm.all_reduce_mhc_post_collapse_norm_and_mixes_prefill_impl(stream.0, &args)
                    .unwrap();
                if mode == 2 {
                    comm.all_reduce_inplace(stream.0, d_mhc_part.ptr, rows * PART_STRIDE, DType::F32)
                        .unwrap();
                }
                stream.sync();
                comm.check_health().unwrap();
                expected_ops += rows.div_ceil(FUSED_PREFILL_MHC_CHUNK_ROWS) as u64;
                if mode == 2 {
                    expected_ops += 1;
                }

                let got_res = d_res_out.download::<bf16>(rows * HC * H);
                let got_li = d_li.download::<bf16>(rows * H);
                let got_pre = if mode == 1 { d_out_pre.download::<f32>(rows * HC) } else { Vec::new() };
                let got_post = if mode == 1 { d_out_post.download::<f32>(rows * HC) } else { Vec::new() };
                let got_comb = if mode == 1 { d_out_comb.download::<f32>(rows * HC * HC) } else { Vec::new() };
                let got_part = if mode == 2 { d_mhc_part.download::<f32>(rows * PART_STRIDE) } else { Vec::new() };

                for (t, exp_res, exp_li, exp_pre, exp_post, exp_comb) in &expected_c[ci] {
                    let t = *t;
                    for d in 0..HC * H {
                        let g = got_res[t * HC * H + d];
                        let e = exp_res[d];
                        assert!(
                            bf16_ulp(g, e) <= 1 || (g.to_f32() - e.to_f32()).abs() <= 1e-4,
                            "rank {rank} rows={rows} mode={mode} t={t} res[{d}] got={} exp={}",
                            g.to_f32(),
                            e.to_f32()
                        );
                    }
                    for c in 0..H {
                        let g = got_li[t * H + c];
                        let e = exp_li[c];
                        assert!(
                            bf16_ulp(g, e) <= 2 || (g.to_f32() - e.to_f32()).abs() <= 1e-3,
                            "rank {rank} rows={rows} mode={mode} t={t} li[{c}] got={} exp={}",
                            g.to_f32(),
                            e.to_f32()
                        );
                    }
                    if mode == 1 {
                        for j in 0..4 {
                            assert!(
                                (got_pre[t * 4 + j] - exp_pre[j]).abs() < 1e-4,
                                "rank {rank} rows={rows} t={t} pre[{j}] got={} exp={}",
                                got_pre[t * 4 + j],
                                exp_pre[j]
                            );
                            assert!(
                                (got_post[t * 4 + j] - exp_post[j]).abs() < 1e-4,
                                "rank {rank} rows={rows} t={t} post[{j}] got={} exp={}",
                                got_post[t * 4 + j],
                                exp_post[j]
                            );
                        }
                        for idx in 0..16 {
                            assert!(
                                (got_comb[t * 16 + idx] - exp_comb[idx]).abs() < 1e-4,
                                "rank {rank} rows={rows} t={t} comb[{idx}] got={} exp={}",
                                got_comb[t * 16 + idx],
                                exp_comb[idx]
                            );
                        }
                    } else if mode == 2 {
                        let row_part = &got_part[t * PART_STRIDE..(t + 1) * PART_STRIDE];
                        assert_eq!(row_part[25], 0.0);
                        assert_eq!(row_part[26], 0.0);
                        assert_eq!(row_part[27], 0.0);
                        let (sh_pre, sh_post, sh_comb) =
                            sinkhorn_cpu(&row_part[..25], &hc_scale_c, &hc_base_c);
                        for j in 0..4 {
                            assert!(
                                (sh_pre[j] - exp_pre[j]).abs() < 1e-4,
                                "rank {rank} rows={rows} mode=2 t={t} pre[{j}] got={} exp={}",
                                sh_pre[j],
                                exp_pre[j]
                            );
                            assert!(
                                (sh_post[j] - exp_post[j]).abs() < 1e-4,
                                "rank {rank} rows={rows} mode=2 t={t} post[{j}] got={} exp={}",
                                sh_post[j],
                                exp_post[j]
                            );
                        }
                        for idx in 0..16 {
                            assert!(
                                (sh_comb[idx] - exp_comb[idx]).abs() < 1e-4,
                                "rank {rank} rows={rows} mode=2 t={t} comb[{idx}] got={} exp={}",
                                sh_comb[idx],
                                exp_comb[idx]
                            );
                        }
                    }
                }

                if rows == 777 && mode == 1 {
                    final_comb_bits = got_comb.iter().map(|v| v.to_bits()).collect();
                }
                if rows == 777 && mode == 2 {
                    final_res_bits = got_res.iter().map(|v| v.to_bits()).collect();
                    final_li_bits = got_li.iter().map(|v| v.to_bits()).collect();
                    final_part_bits = got_part.iter().map(|v| v.to_bits()).collect();
                }
            }

            // Verify clean epoch handoff to standalone `all_reduce_inplace` after multi-chunk prefill.
            let d_ar = DevBuf::new(64);
            let ar_vals: Vec<f32> = (0..16)
                .map(|i| (rank as f32 + 1.0) * (i as f32 + 2.5))
                .collect();
            d_ar.upload(&ar_vals);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar.ptr, 16, DType::F32)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            expected_ops += 1;
            let ar_out = d_ar.download::<f32>(16);
            for i in 0..16 {
                assert!((ar_out[i] - 3.0 * (i as f32 + 2.5)).abs() < 1e-5);
            }

            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= expected_ops {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(comm.stats().ops_posted, expected_ops);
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
