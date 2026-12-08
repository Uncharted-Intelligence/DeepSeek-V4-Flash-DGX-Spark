// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use half::{bf16, f16};
use std::sync::Mutex;
use dsv4_core::{Codebook, DevicePtr};

/// Serializes GPU tests in this binary so global-mode CUDA graph capture (`cudaStreamCaptureModeGlobal`)
/// in one test never races with `cudaMalloc`/`cudaMemcpy`/`cublasCreate` in another test thread.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
use dsv4_cuda::{CudaEvent, CudaStream, DeviceBuffer};
use dsv4_exl3::cpu_ref::{
    exl3_decode_mcg, exl3_decode_mul1, exl3_linear_ref, had128_blocks_inplace, mhc_compute_mixes_ref,
    mhc_post_collapse_norm_ref, mxfp8_bmm_ref, router_topk_ref,
};
use dsv4_exl3::{
    CudaExl3Kernels, Exl3Kernels, MoeBankView, MoePrefillMode, DEFAULT_IMAGE_SENTINEL_LO,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn next_i16(&mut self) -> i16 {
        (self.next_u64() & 0xFFFF) as i16
    }

    fn bf16_vec(&mut self, len: usize, scale: f32) -> Vec<bf16> {
        (0..len)
            .map(|_| bf16::from_f32(self.next_f32(-scale, scale)))
            .collect()
    }

    fn f16_vec(&mut self, len: usize, scale: f32) -> Vec<f16> {
        (0..len)
            .map(|_| f16::from_f32(self.next_f32(-scale, scale)))
            .collect()
    }

    fn trellis_vec(&mut self, k_in: usize, n_out: usize, k_bits: usize) -> Vec<i16> {
        let words = (k_in / 16) * (n_out / 16) * 16 * k_bits;
        (0..words).map(|_| self.next_i16()).collect()
    }
}

fn assert_bf16_close(got: &[bf16], want: &[f32], abs_tol: f32, rel_tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let gf = g.to_f32();
        let err = (gf - w).abs();
        let bound = abs_tol + rel_tol * w.abs();
        if err > max_err {
            max_err = err;
            worst_idx = i;
        }
        assert!(
            err <= bound,
            "{label}[{i}]: got={gf}, want={w}, err={err} > bound={bound}"
        );
    }
    let _ = (max_err, worst_idx);
}

#[test]
fn gpu_moe_pipe_decode_shared_pad_wide_ua2_and_prefill_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_moe_pipe_decode_shared_pad_wide_ua2_and_prefill_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let hidden = 256usize;
    let inter = 128usize;
    let num_experts = 12usize;
    let kernels = CudaExl3Kernels::new(0, hidden, inter).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0xCAFE_BABE_9876_5432);

    // Build mixed-K bank: physical slots 0..12 span K in {2, 3, 4, 5}, plus slot 12 = shared expert (K=5).
    let k_schedule: Vec<(usize, usize)> = (0..num_experts)
        .map(|p| {
            let kgu = 2 + (p / 3); // 0..2:K2, 3..5:K3, 6..8:K4, 9..11:K5
            let kd = 2 + ((p + 1) / 3).min(3);
            (kgu, kd)
        })
        .chain(std::iter::once((5, 5))) // slot E = shared expert
        .collect();
    let total_slots = num_experts + 1;

    struct ExpHost {
        w1: Vec<i16>,
        w3: Vec<i16>,
        w2: Vec<i16>,
        su1: Vec<f16>,
        su3: Vec<f16>,
        sv1: Vec<f16>,
        sv3: Vec<f16>,
        d_su: Vec<f16>,
        d_sv: Vec<f16>,
        kgu: usize,
        kd: usize,
    }

    let mut exps = Vec::with_capacity(total_slots);
    let mut w13_bank: Vec<i16> = Vec::new();
    let mut w2_bank: Vec<i16> = Vec::new();
    let mut off1 = Vec::with_capacity(total_slots);
    let mut off3 = Vec::with_capacity(total_slots);
    let mut off2 = Vec::with_capacity(total_slots);
    let mut k_gu_arr = Vec::with_capacity(total_slots);
    let mut k_d_arr = Vec::with_capacity(total_slots);
    let mut gu_suh = Vec::with_capacity(total_slots * 2 * hidden);
    let mut gu_svh = Vec::with_capacity(total_slots * 2 * inter);
    let mut d_suh = Vec::with_capacity(total_slots * inter);
    let mut d_svh = Vec::with_capacity(total_slots * hidden);

    for &(kgu, kd) in &k_schedule {
        let w1 = rng.trellis_vec(hidden, inter, kgu);
        let w3 = rng.trellis_vec(hidden, inter, kgu);
        let w2 = rng.trellis_vec(inter, hidden, kd);
        let su1 = rng.f16_vec(hidden, 0.5);
        let su3 = rng.f16_vec(hidden, 0.5);
        let sv1 = rng.f16_vec(inter, 0.5);
        let sv3 = rng.f16_vec(inter, 0.5);
        let ds = rng.f16_vec(inter, 0.5);
        let dv = rng.f16_vec(hidden, 0.5);

        // 256-byte alignment (128 i16 words)
        let pad13 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad13, 0);
        off1.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w1);
        let pad13b = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad13b, 0);
        off3.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w3);

        let pad2 = (128 - (w2_bank.len() % 128)) % 128;
        w2_bank.resize(w2_bank.len() + pad2, 0);
        off2.push((w2_bank.len() * 2) as i64);
        w2_bank.extend_from_slice(&w2);

        k_gu_arr.push(kgu as i32);
        k_d_arr.push(kd as i32);
        gu_suh.extend_from_slice(&su1);
        gu_suh.extend_from_slice(&su3);
        gu_svh.extend_from_slice(&sv1);
        gu_svh.extend_from_slice(&sv3);
        d_suh.extend_from_slice(&ds);
        d_svh.extend_from_slice(&dv);

        exps.push(ExpHost {
            w1,
            w3,
            w2,
            su1,
            su3,
            sv1,
            sv3,
            d_su: ds,
            d_sv: dv,
            kgu,
            kd,
        });
    }

    let d_w13 = DeviceBuffer::from_slice(&w13_bank).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_bank).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh).unwrap();

    let bank_with_shared = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gu_suh.as_ptr(),
        gu_svh: d_gu_svh.as_ptr(),
        d_suh: d_d_suh.as_ptr(),
        d_svh: d_d_svh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: true,
    };

    let cpu_moe = |x: &[bf16],
                   ids: &[i32],
                   ws: &[f32],
                   pad: &[u8],
                   rows: usize,
                   topk: usize,
                   with_shared: bool,
                   union_top5: bool,
                   limit: f32|
     -> Vec<f32> {
        let mut out = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            if !pad.is_empty() && pad[r] != 0 {
                continue;
            }
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut picks: Vec<(usize, f32)> = Vec::new();
            for j in 0..topk {
                let id = ids[r * topk + j];
                if id < 0 {
                    continue;
                }
                if union_top5 && rows <= 8 && topk == 6 && j == 5 {
                    let mut shared_other = false;
                    for r2 in 0..rows {
                        if r2 == r || (!pad.is_empty() && pad[r2] != 0) {
                            continue;
                        }
                        if (0..topk).any(|j2| ids[r2 * topk + j2] == id) {
                            shared_other = true;
                            break;
                        }
                    }
                    if !shared_other {
                        continue;
                    }
                }
                picks.push((id as usize, ws[r * topk + j]));
            }
            if with_shared {
                picks.push((num_experts, 1.0));
            }
            for (p, wgt) in picks {
                let e = &exps[p];
                let g = exl3_linear_ref(xr, 1, &e.w1, &e.su1, &e.sv1, hidden, inter, e.kgu);
                let u = exl3_linear_ref(xr, 1, &e.w3, &e.su3, &e.sv3, hidden, inter, e.kgu);
                let mut act = vec![bf16::ZERO; inter];
                for c in 0..inter {
                    let gv = g[c].min(limit);
                    let uv = u[c].clamp(-limit, limit);
                    act[c] = bf16::from_f32((gv / (1.0 + (-gv).exp())) * uv);
                }
                let y = exl3_linear_ref(&act, 1, &e.w2, &e.d_su, &e.d_sv, inter, hidden, e.kd);
                for c in 0..hidden {
                    out[r * hidden + c] += wgt * y[c];
                }
            }
        }
        out
    };

    // 1. Decode `rows = 6, topk = 6`, row 5 is padded, mixed K=2..5 + fused shared slot E.
    let rows = 6;
    let topk = 6;
    let limit = 10.0f32;
    let x = rng.bf16_vec(rows * hidden, 0.4);
    let ids: Vec<i32> = vec![
        0, 3, 6, 9, 1, 11, // row 0: 6th pick = 11 (unshared!)
        0, 4, 7, 10, 2, 3, // row 1: 6th pick = 3 (shared with row 0!)
        1, 5, 8, 9, 4, 2,  // row 2: 6th pick = 2 (shared with row 1!)
        2, 6, 7, 10, 5, 8, // row 3: 6th pick = 8 (shared with row 2!)
        0, 1, 2, 3, 4, 5,  // row 4
        11, 10, 9, 8, 7, 6, // row 5: PADDED -> must produce exact zero & must NOT keep row 0's 11 alive under ua2!
    ];
    let weights: Vec<f32> = (0..rows * topk).map(|i| 0.15 + 0.02 * ((i % 6) as f32)).collect();
    let pad: Vec<u8> = vec![0, 0, 0, 0, 0, 1];

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
    let d_w = DeviceBuffer::from_slice(&weights).unwrap();
    let d_pad = DeviceBuffer::from_slice(&pad).unwrap();
    let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

    // Test lossless default (`wide_down_tile = false`) inside a captured CUDA graph + 2x replay!
    stream.begin_capture().unwrap();
    kernels
        .moe_prep_and_grouped_pipe(
            stream,
            d_x.as_ptr(),
            d_ids.as_ptr(),
            d_w.as_ptr(),
            d_pad.as_ptr(),
            &bank_with_shared,
            d_out.as_ptr(),
            rows,
            topk,
            limit,
            false,
        )
        .unwrap();
    let exec = stream.end_capture_instantiate().unwrap();
    exec.launch(stream).unwrap();
    stream.sync().unwrap();
    let got_dec1: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();

    d_out.zero_async(stream).unwrap();
    exec.launch(stream).unwrap();
    stream.sync().unwrap();
    let got_dec2: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();
    assert_eq!(got_dec1, got_dec2, "MoE CUDA graph replay must be bit-exact");
    exec.destroy().unwrap();

    let want_dec = cpu_moe(&x, &ids, &weights, &pad, rows, topk, true, false, limit);
    assert_bf16_close(&got_dec1, &want_dec, 0.15, 0.03, "moe_pipe decode + shared");
    // Verify padded row 5 is strictly zero.
    assert!(
        got_dec1[5 * hidden..6 * hidden]
            .iter()
            .all(|v| v.to_f32() == 0.0),
        "padded row must output exact zero"
    );

    // 2. Test `wide_down_tile = true` + `union_top5 = true` (`ua2`) with `has_shared_slot = true`!
    kernels
        .moe_prep_and_grouped_pipe_full(
            stream,
            d_x.as_ptr(),
            d_ids.as_ptr(),
            d_w.as_ptr(),
            DevicePtr::NULL,
            d_pad.as_ptr(),
            &bank_with_shared,
            d_out.as_ptr(),
            rows,
            topk,
            limit,
            true,
            true,
            0b11_1100, // WidthSet <2,3,4,5>
            0b11_1100,
        )
        .unwrap();
    stream.sync().unwrap();
    let got_ua2: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();
    let want_ua2 = cpu_moe(&x, &ids, &weights, &pad, rows, topk, true, true, limit);
    assert_bf16_close(&got_ua2, &want_ua2, 0.15, 0.03, "moe_pipe ua2 + shared slot");

    // 2b. Test trait `Exl3Kernels::moe_prep_and_grouped_pipe_ext` with non-identity `bank.perm`!
    let perm_rev: Vec<i64> = (0..num_experts as i64).rev().collect();
    let d_perm_rev = DeviceBuffer::from_slice(&perm_rev).unwrap();
    let bank_perm = MoeBankView {
        perm: d_perm_rev.as_ptr(),
        ..bank_with_shared
    };
    let logical_ids: Vec<i32> = ids
        .iter()
        .map(|&p| (num_experts as i32 - 1) - p)
        .collect();
    let d_lids = DeviceBuffer::from_slice(&logical_ids).unwrap();
    d_out.zero_async(stream).unwrap();
    kernels
        .moe_prep_and_grouped_pipe_ext(
            stream,
            d_x.as_ptr(),
            d_lids.as_ptr(),
            d_w.as_ptr(),
            d_pad.as_ptr(),
            &bank_perm,
            d_out.as_ptr(),
            rows,
            topk,
            limit,
            false,
            true,
        )
        .unwrap();
    stream.sync().unwrap();
    let got_perm_ua2: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();
    assert_bf16_close(
        &got_perm_ua2,
        &want_ua2,
        0.15,
        0.03,
        "trait moe_prep_and_grouped_pipe_ext + bank.perm + ua2",
    );

    // 3. Test standalone `moe_prep` with `perm` + `padding_mask` + `union_top5`.
    let perm: Vec<i64> = (0..num_experts as i64).rev().collect();
    let d_perm = DeviceBuffer::from_slice(&perm).unwrap();
    let d_x16 = DeviceBuffer::alloc(rows * hidden * 2).unwrap();
    let d_sel = DeviceBuffer::alloc(rows * topk * 4).unwrap();
    let d_rw16 = DeviceBuffer::alloc(rows * topk * 2).unwrap();
    kernels
        .moe_prep(
            stream,
            d_x.as_ptr(),
            d_ids.as_ptr(),
            d_w.as_ptr(),
            d_perm.as_ptr(),
            d_pad.as_ptr(),
            rows,
            hidden,
            topk,
            num_experts,
            true,
            d_x16.as_ptr(),
            d_sel.as_ptr(),
            d_rw16.as_ptr(),
        )
        .unwrap();
    stream.sync().unwrap();
    let got_sel: Vec<i32> = d_sel.copy_to_vec(rows * topk).unwrap();
    let got_rw16: Vec<f16> = d_rw16.copy_to_vec(rows * topk).unwrap();
    // Row 0's 6th pick (id=11) is unshared among non-padded rows => must be masked to -1 & weight 0!
    assert_eq!(got_sel[5], -1);
    assert_eq!(got_rw16[5].to_f32(), 0.0);
    // Row 1's 6th pick (id=3) is shared with row 0 => kept & mapped through perm[3] = 8!
    assert_eq!(got_sel[topk + 5], perm[3] as i32);
    assert!(got_rw16[topk + 5].to_f32() > 0.0);
    // Padded row 5 => all -1 and 0 weight.
    assert!(got_sel[5 * topk..6 * topk].iter().all(|&s| s == -1));

    // 4. Test Prefill MoE path (`rows = 48, topk = 6, shared = 1 -> 336 slots > 256`),
    //    routing only to experts {0, 3, 6, 9, 10, 11} so experts {1, 2, 4, 5, 7, 8} are empty & skipped!
    let pre_rows = 48usize;
    let pre_x = rng.bf16_vec(pre_rows * hidden, 0.35);
    let active_exps = [0i32, 3, 6, 9, 10, 11];
    let mut pre_ids = Vec::with_capacity(pre_rows * topk);
    let mut pre_w = Vec::with_capacity(pre_rows * topk);
    for r in 0..pre_rows {
        for j in 0..topk {
            pre_ids.push(active_exps[(r + j) % active_exps.len()]);
            pre_w.push(0.25);
        }
    }
    let d_px = DeviceBuffer::from_slice(&pre_x).unwrap();
    let d_pids = DeviceBuffer::from_slice(&pre_ids).unwrap();
    let d_pw = DeviceBuffer::from_slice(&pre_w).unwrap();
    let d_pout = DeviceBuffer::alloc_zeroed(pre_rows * hidden * 2).unwrap();

    kernels
        .moe_prep_and_grouped_pipe(
            stream,
            d_px.as_ptr(),
            d_pids.as_ptr(),
            d_pw.as_ptr(),
            DevicePtr::NULL,
            &bank_with_shared,
            d_pout.as_ptr(),
            pre_rows,
            topk,
            limit,
            false,
        )
        .unwrap();
    stream.sync().unwrap();

    let got_pre: Vec<bf16> = d_pout.copy_to_vec(pre_rows * hidden).unwrap();
    let want_pre = cpu_moe(&pre_x, &pre_ids, &pre_w, &[], pre_rows, topk, true, false, limit);
    assert_bf16_close(&got_pre, &want_pre, 0.15, 0.03, "moe prefill M16 skipping empty experts");

    stream.destroy().unwrap();
}

#[test]
fn gpu_router_topk_tie_break_nan_bias_vl_and_prefill_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_router_topk_tie_break_nan_bias_vl_and_prefill_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let hidden = 256usize;
    let num_experts = 384usize;
    let topk = 6usize;
    let scale = 1.5f32;
    let kernels = CudaExl3Kernels::new(0, hidden, 128).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x1122_3344_5566_7788);

    // 1. Decode fused router_topk (`rows = 6`) with `bias_vl` image sentinels + NaN handling!
    let rows = 6usize;
    let x = rng.bf16_vec(rows * hidden, 0.3);
    let w = rng.bf16_vec(num_experts * hidden, 0.3);
    let mut bias: Vec<f32> = (0..num_experts).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let bias_vl: Vec<f32> = (0..num_experts)
        .map(|i| if (10..16).contains(&i) { 50.0 } else { -1.0 })
        .collect();
    // Inject NaN into expert 0's bias: must be replaced with -1e30 and NOT chosen!
    bias[0] = f32::NAN;
    let token_ids: Vec<i64> = vec![
        42,
        DEFAULT_IMAGE_SENTINEL_LO,
        100,
        DEFAULT_IMAGE_SENTINEL_LO + 4,
        DEFAULT_IMAGE_SENTINEL_LO + 5, // outside sentinel range -> regular bias
        7,
    ];

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&w).unwrap();
    let d_b = DeviceBuffer::from_slice(&bias).unwrap();
    let d_bvl = DeviceBuffer::from_slice(&bias_vl).unwrap();
    let d_tids = DeviceBuffer::from_slice(&token_ids).unwrap();
    let d_oids = DeviceBuffer::alloc_zeroed(rows * topk * 4).unwrap();
    let d_ow = DeviceBuffer::alloc_zeroed(rows * topk * 4).unwrap();

    kernels
        .router_topk(
            stream,
            d_x.as_ptr(),
            d_w.as_ptr(),
            d_b.as_ptr(),
            d_bvl.as_ptr(),
            d_tids.as_ptr(),
            d_oids.as_ptr(),
            d_ow.as_ptr(),
            rows,
            num_experts,
            hidden,
            topk,
            scale,
        )
        .unwrap();
    stream.sync().unwrap();

    let got_ids: Vec<i32> = d_oids.copy_to_vec(rows * topk).unwrap();
    let got_w: Vec<f32> = d_ow.copy_to_vec(rows * topk).unwrap();
    let (want_ids, want_w) = router_topk_ref(
        &x,
        &w,
        &bias,
        Some(&bias_vl),
        Some(&token_ids),
        DEFAULT_IMAGE_SENTINEL_LO,
        rows,
        num_experts,
        hidden,
        topk,
        scale,
    );
    assert_eq!(got_ids, want_ids, "router_topk decode ids mismatch");
    for (i, (&g, &w)) in got_w.iter().zip(want_w.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "router_topk decode w[{i}]: {g} vs {w}");
    }
    // Check image-sentinel rows (1 & 3) picked experts 10..16, and row 0 did NOT pick NaN expert 0.
    assert!(!got_ids[0..topk].contains(&0), "NaN expert 0 must not be picked");
    for &img_row in &[1usize, 3usize] {
        let mut chosen = got_ids[img_row * topk..(img_row + 1) * topk].to_vec();
        chosen.sort();
        assert_eq!(chosen, vec![10, 11, 12, 13, 14, 15]);
    }
    // Verify renorm sum == 1.5 for every row.
    for r in 0..rows {
        let sum: f32 = got_w[r * topk..(r + 1) * topk].iter().sum();
        assert!((sum - scale).abs() < 1e-4, "row {r} weight sum {sum} != {scale}");
    }

    // 2. Exact lowest-index tie-breaking test (all weights & biases identical!).
    let w_tie = vec![bf16::ZERO; num_experts * hidden];
    let b_tie = vec![0.25f32; num_experts];
    let d_wtie = DeviceBuffer::from_slice(&w_tie).unwrap();
    let d_btie = DeviceBuffer::from_slice(&b_tie).unwrap();
    kernels
        .router_topk(
            stream,
            d_x.as_ptr(),
            d_wtie.as_ptr(),
            d_btie.as_ptr(),
            DevicePtr::NULL,
            DevicePtr::NULL,
            d_oids.as_ptr(),
            d_ow.as_ptr(),
            2,
            num_experts,
            hidden,
            topk,
            scale,
        )
        .unwrap();
    stream.sync().unwrap();
    let tie_ids: Vec<i32> = d_oids.copy_to_vec(2 * topk).unwrap();
    assert_eq!(&tie_ids[0..topk], &[0, 1, 2, 3, 4, 5]);
    assert_eq!(&tie_ids[topk..2 * topk], &[0, 1, 2, 3, 4, 5]);

    // 2b. Deep-negative logit (`l = -20.0`) softplus precision check (`log1pf(expf(l))` must NOT flush to 0!).
    {
        let mut x_neg = vec![bf16::ZERO; hidden];
        x_neg[0] = bf16::from_f32(1.0);
        let mut w_neg = vec![bf16::ZERO; num_experts * hidden];
        for e in 0..num_experts {
            // Experts 0..6 get exact BF16 steps -20.0, -19.75, ..., -18.75 (below -17 where logf(1+expf) flushes to 0!)
            let l_val = if e < 6 { -20.0 + 0.25 * (e as f32) } else { -40.0 };
            w_neg[e * hidden] = bf16::from_f32(l_val);
        }
        let b_zero = vec![0.0f32; num_experts];
        let d_xn = DeviceBuffer::from_slice(&x_neg).unwrap();
        let d_wn = DeviceBuffer::from_slice(&w_neg).unwrap();
        let d_bz = DeviceBuffer::from_slice(&b_zero).unwrap();
        let d_on_ids = DeviceBuffer::alloc_zeroed(topk * 4).unwrap();
        let d_on_w = DeviceBuffer::alloc_zeroed(topk * 4).unwrap();
        kernels
            .router_topk(
                stream,
                d_xn.as_ptr(),
                d_wn.as_ptr(),
                d_bz.as_ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                d_on_ids.as_ptr(),
                d_on_w.as_ptr(),
                1,
                num_experts,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_nids: Vec<i32> = d_on_ids.copy_to_vec(topk).unwrap();
        let got_nw: Vec<f32> = d_on_w.copy_to_vec(topk).unwrap();
        let (want_nids, want_nw) = router_topk_ref(
            &x_neg,
            &w_neg,
            &b_zero,
            None,
            None,
            DEFAULT_IMAGE_SENTINEL_LO,
            1,
            num_experts,
            hidden,
            topk,
            scale,
        );
        assert_eq!(got_nids, want_nids, "deep-negative softplus ids mismatch");
        assert_eq!(got_nids, vec![5, 4, 3, 2, 1, 0]);
        for (i, (&g, &w)) in got_nw.iter().zip(want_nw.iter()).enumerate() {
            assert!(g > 0.0, "deep-negative softplus flushed to 0 at slot {i}");
            assert!((g - w).abs() < 1e-4, "deep-negative softplus w[{i}]: {g} vs {w}");
        }
    }

    // 3. Prefill general router_topk (`rows = 16 > 8`) parity.
    let pre_rows = 16usize;
    let px = rng.bf16_vec(pre_rows * hidden, 0.3);
    let d_px = DeviceBuffer::from_slice(&px).unwrap();
    let d_poids = DeviceBuffer::alloc_zeroed(pre_rows * topk * 4).unwrap();
    let d_pow = DeviceBuffer::alloc_zeroed(pre_rows * topk * 4).unwrap();
    kernels
        .router_topk(
            stream,
            d_px.as_ptr(),
            d_w.as_ptr(),
            d_b.as_ptr(),
            DevicePtr::NULL,
            DevicePtr::NULL,
            d_poids.as_ptr(),
            d_pow.as_ptr(),
            pre_rows,
            num_experts,
            hidden,
            topk,
            scale,
        )
        .unwrap();
    stream.sync().unwrap();
    let got_pids: Vec<i32> = d_poids.copy_to_vec(pre_rows * topk).unwrap();
    let got_pw: Vec<f32> = d_pow.copy_to_vec(pre_rows * topk).unwrap();
    let (want_pids, want_pw) = router_topk_ref(
        &px,
        &w,
        &bias,
        None,
        None,
        DEFAULT_IMAGE_SENTINEL_LO,
        pre_rows,
        num_experts,
        hidden,
        topk,
        scale,
    );
    assert_eq!(got_pids, want_pids, "router_topk prefill ids mismatch");
    for (i, (&g, &w)) in got_pw.iter().zip(want_pw.iter()).enumerate() {
        assert!((g - w).abs() < 1e-4, "router_topk prefill w[{i}]: {g} vs {w}");
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_mhc_sinkhorn_post_collapse_rms_norm_and_embed_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_mhc_sinkhorn_post_collapse_rms_norm_and_embed_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let hidden = 512usize;
    let hc = 4usize;
    let kernels = CudaExl3Kernels::new(0, hidden, 128).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0xABCD_EF01_2345_6789);

    // 1. mHC 20-iter Sinkhorn-Knopp parity (`hc_post_alpha = 2.0`, `hc_eps = 1e-6`).
    let rows = 6usize;
    let residual = rng.bf16_vec(rows * hc * hidden, 0.6);
    let mix_size = hc * (hc + 2);
    let hc_fn: Vec<f32> = (0..mix_size * hc * hidden)
        .map(|_| rng.next_f32(-0.04, 0.04))
        .collect();
    let hc_scale = [0.85f32, 1.15f32, 0.95f32];
    let hc_base: Vec<f32> = (0..mix_size).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let rms_eps = 1e-6f32;
    let hc_eps = 1e-6f32;
    let hc_post_alpha = 2.0f32;
    let sinkhorn_iters = 20usize;

    let d_res = DeviceBuffer::from_slice(&residual).unwrap();
    let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
    let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
    let d_base = DeviceBuffer::from_slice(&hc_base).unwrap();
    let d_pre = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
    let d_post = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
    let d_comb = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

    kernels
        .mhc_compute_mixes(
            stream,
            d_res.as_ptr(),
            d_fn.as_ptr(),
            d_sc.as_ptr(),
            d_base.as_ptr(),
            d_pre.as_ptr(),
            d_post.as_ptr(),
            d_comb.as_ptr(),
            rows,
            hidden,
            hc,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
        .unwrap();
    stream.sync().unwrap();

    let got_pre: Vec<f32> = d_pre.copy_to_vec(rows * hc).unwrap();
    let got_post: Vec<f32> = d_post.copy_to_vec(rows * hc).unwrap();
    let got_comb: Vec<f32> = d_comb.copy_to_vec(rows * hc * hc).unwrap();
    let (want_pre, want_post, want_comb) = mhc_compute_mixes_ref(
        &residual,
        &hc_fn,
        &hc_scale,
        &hc_base,
        rows,
        hidden,
        hc,
        rms_eps,
        hc_eps,
        hc_post_alpha,
        sinkhorn_iters,
    );

    for (i, (&g, &w)) in got_pre.iter().zip(want_pre.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "mhc pre[{i}]: {g} vs {w}");
    }
    for (i, (&g, &w)) in got_post.iter().zip(want_post.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "mhc post[{i}]: {g} vs {w}");
    }
    for (i, (&g, &w)) in got_comb.iter().zip(want_comb.iter()).enumerate() {
        assert!((g - w).abs() < 1e-5, "mhc comb[{i}]: {g} vs {w}");
    }
    // Verify doubly-stochastic Sinkhorn property (every row & col sums to ~1.0).
    for t in 0..rows {
        for r in 0..hc {
            let rsum: f32 = (0..hc).map(|c| got_comb[(t * hc + r) * hc + c]).sum();
            let csum: f32 = (0..hc).map(|c| got_comb[(t * hc + c) * hc + r]).sum();
            assert!((rsum - 1.0).abs() < 1e-3, "Sinkhorn row sum {rsum}");
            assert!((csum - 1.0).abs() < 1e-3, "Sinkhorn col sum {csum}");
        }
    }

    // 2. mHC post + collapse + RMSNorm parity (decode fast path).
    let x = rng.bf16_vec(rows * hidden, 0.6);
    let norm_w = rng.bf16_vec(hidden, 1.0);
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
    let d_rout = DeviceBuffer::alloc_zeroed(rows * hc * hidden * 2).unwrap();
    let d_lin = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

    kernels
        .mhc_post_collapse_norm(
            stream,
            d_x.as_ptr(),
            d_res.as_ptr(),
            d_comb.as_ptr(),
            d_post.as_ptr(),
            d_pre.as_ptr(),
            d_nw.as_ptr(),
            d_rout.as_ptr(),
            d_lin.as_ptr(),
            rows,
            hidden,
            1e-20,
        )
        .unwrap();
    stream.sync().unwrap();

    let got_rout: Vec<bf16> = d_rout.copy_to_vec(rows * hc * hidden).unwrap();
    let got_lin: Vec<bf16> = d_lin.copy_to_vec(rows * hidden).unwrap();
    let (want_rout, want_lin) = mhc_post_collapse_norm_ref(
        &x,
        &residual,
        &want_comb,
        &want_post,
        &want_pre,
        &norm_w,
        rows,
        hidden,
        1e-20,
    );
    let want_rout_f32: Vec<f32> = want_rout.iter().map(|v| v.to_f32()).collect();
    let want_lin_f32: Vec<f32> = want_lin.iter().map(|v| v.to_f32()).collect();
    assert_bf16_close(&got_rout, &want_rout_f32, 0.02, 0.015, "mhc residual_out");
    assert_bf16_close(&got_lin, &want_lin_f32, 0.02, 0.015, "mhc layer_input");

    // 2b. Verify mHC prefill fallback path (`rows = 300 > 256`), broadcast, post_update, head_collapse, bf16_add_inplace.
    {
        let pre_rows = 300usize;
        let px = rng.bf16_vec(pre_rows * hidden, 0.5);
        let pres = rng.bf16_vec(pre_rows * hc * hidden, 0.5);
        let mut pcomb = Vec::with_capacity(pre_rows * hc * hc);
        let mut ppost = Vec::with_capacity(pre_rows * hc);
        let mut ppre = Vec::with_capacity(pre_rows * hc);
        for t in 0..pre_rows {
            let s = t % rows;
            pcomb.extend_from_slice(&want_comb[s * hc * hc..(s + 1) * hc * hc]);
            ppost.extend_from_slice(&want_post[s * hc..(s + 1) * hc]);
            ppre.extend_from_slice(&want_pre[s * hc..(s + 1) * hc]);
        }
        let d_px = DeviceBuffer::from_slice(&px).unwrap();
        let d_pres = DeviceBuffer::from_slice(&pres).unwrap();
        let d_pcomb = DeviceBuffer::from_slice(&pcomb).unwrap();
        let d_ppost = DeviceBuffer::from_slice(&ppost).unwrap();
        let d_ppre = DeviceBuffer::from_slice(&ppre).unwrap();
        let d_prout = DeviceBuffer::alloc_zeroed(pre_rows * hc * hidden * 2).unwrap();
        let d_plin = DeviceBuffer::alloc_zeroed(pre_rows * hidden * 2).unwrap();
        kernels
            .mhc_post_collapse_norm(
                stream,
                d_px.as_ptr(),
                d_pres.as_ptr(),
                d_pcomb.as_ptr(),
                d_ppost.as_ptr(),
                d_ppre.as_ptr(),
                d_nw.as_ptr(),
                d_prout.as_ptr(),
                d_plin.as_ptr(),
                pre_rows,
                hidden,
                1e-20,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_plin: Vec<bf16> = d_plin.copy_to_vec(pre_rows * hidden).unwrap();
        let (_, want_plin) = mhc_post_collapse_norm_ref(
            &px,
            &pres,
            &pcomb,
            &ppost,
            &ppre,
            &norm_w,
            pre_rows,
            hidden,
            1e-20,
        );
        let want_plin_f32: Vec<f32> = want_plin.iter().map(|v| v.to_f32()).collect();
        assert_bf16_close(&got_plin, &want_plin_f32, 0.02, 0.015, "mhc prefill layer_input");

        // Broadcast + head_collapse + bf16_add_inplace smoke & numerical check.
        let d_bcast = DeviceBuffer::alloc_zeroed(rows * hc * hidden * 2).unwrap();
        kernels
            .mhc_broadcast_input(stream, d_x.as_ptr(), d_bcast.as_ptr(), rows, hc, hidden)
            .unwrap();
        let hfn: Vec<f32> = (0..hc * hc * hidden).map(|_| rng.next_f32(-0.02, 0.02)).collect();
        let hsc = [1.0f32];
        let hbase = vec![0.1f32; hc];
        let d_hfn = DeviceBuffer::from_slice(&hfn).unwrap();
        let d_hsc = DeviceBuffer::from_slice(&hsc).unwrap();
        let d_hbase = DeviceBuffer::from_slice(&hbase).unwrap();
        let d_hout = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();
        kernels
            .mhc_head_collapse(
                stream,
                d_bcast.as_ptr(),
                d_hfn.as_ptr(),
                d_hsc.as_ptr(),
                d_hbase.as_ptr(),
                d_hout.as_ptr(),
                rows,
                hidden,
                hc,
                rms_eps,
                hc_eps,
            )
            .unwrap();
        kernels
            .bf16_add_inplace(stream, d_hout.as_ptr(), d_x.as_ptr(), rows * hidden)
            .unwrap();
        stream.sync().unwrap();
        let got_hout: Vec<bf16> = d_hout.copy_to_vec(rows * hidden).unwrap();
        assert!(got_hout.iter().all(|v| v.to_f32().is_finite()));
    }

    // 3. Standalone RMSNorm (`eps = 1e-20`) & Embed lookup.
    let d_rn = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();
    kernels
        .rms_norm(stream, d_x.as_ptr(), d_nw.as_ptr(), d_rn.as_ptr(), rows, hidden, 1e-20)
        .unwrap();
    stream.sync().unwrap();
    let got_rn: Vec<bf16> = d_rn.copy_to_vec(rows * hidden).unwrap();
    let mut want_rn = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let sq: f32 = x[r * hidden..(r + 1) * hidden]
            .iter()
            .map(|v| v.to_f32() * v.to_f32())
            .sum();
        let sc = 1.0 / (sq / (hidden as f32) + 1e-20f32).sqrt();
        for c in 0..hidden {
            want_rn[r * hidden + c] = x[r * hidden + c].to_f32() * sc * norm_w[c].to_f32();
        }
    }
    assert_bf16_close(&got_rn, &want_rn, 0.015, 0.01, "rms_norm eps=1e-20");

    let vocab = 32usize;
    let table = rng.bf16_vec(vocab * hidden, 1.0);
    let ids_i32 = vec![0i32, 7, 31, 15];
    let d_tbl = DeviceBuffer::from_slice(&table).unwrap();
    let d_ids = DeviceBuffer::from_slice(&ids_i32).unwrap();
    let d_emb = DeviceBuffer::alloc_zeroed(ids_i32.len() * hidden * 2).unwrap();
    kernels
        .embed_lookup_i32(
            stream,
            d_ids.as_ptr(),
            d_tbl.as_ptr(),
            d_emb.as_ptr(),
            ids_i32.len(),
            vocab,
            hidden,
        )
        .unwrap();
    stream.sync().unwrap();
    let got_emb: Vec<bf16> = d_emb.copy_to_vec(ids_i32.len() * hidden).unwrap();
    for (r, &id) in ids_i32.iter().enumerate() {
        assert_eq!(
            &got_emb[r * hidden..(r + 1) * hidden],
            &table[(id as usize) * hidden..(id as usize + 1) * hidden]
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_bf16_row_gemv_and_mxfp8_gemv_bmm_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_bf16_row_gemv_and_mxfp8_gemv_bmm_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::new(0, 512, 128).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x5555_AAAA_3333_CCCC);

    // 1. BF16 row-GEMV (decode rows=1, 6 AND prefill rows=18; both F32 and BF16 output).
    let k = 512usize;
    let n = 192usize;
    let w = rng.bf16_vec(n * k, 0.4);
    let d_w = DeviceBuffer::from_slice(&w).unwrap();

    for rows in [1usize, 6, 18] {
        let x = rng.bf16_vec(rows * k, 0.4);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_f32 = DeviceBuffer::alloc_zeroed(rows * n * 4).unwrap();
        let d_bf16 = DeviceBuffer::alloc_zeroed(rows * n * 2).unwrap();

        kernels
            .bf16_row_gemv(stream, d_x.as_ptr(), d_w.as_ptr(), d_f32.as_ptr(), rows, k, n, true)
            .unwrap();
        kernels
            .bf16_row_gemv(stream, d_x.as_ptr(), d_w.as_ptr(), d_bf16.as_ptr(), rows, k, n, false)
            .unwrap();
        stream.sync().unwrap();

        let got_f32: Vec<f32> = d_f32.copy_to_vec(rows * n).unwrap();
        let got_bf16: Vec<bf16> = d_bf16.copy_to_vec(rows * n).unwrap();
        let mut want = vec![0.0f32; rows * n];
        for r in 0..rows {
            for c in 0..n {
                let mut s = 0.0f32;
                for j in 0..k {
                    s += x[r * k + j].to_f32() * w[c * k + j].to_f32();
                }
                want[r * n + c] = s;
            }
        }
        for (i, (&g, &w)) in got_f32.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() < 1e-3, "bf16_row_gemv f32 rows={rows}[{i}]: {g} vs {w}");
        }
        assert_bf16_close(&got_bf16, &want, 0.02, 0.01, &format!("bf16_row_gemv bf16 rows={rows}"));
    }

    // 2. Native MXFP8 GEMV (groups=1) & batched MXFP8 BMM (groups=4, drafter wo_a shape)
    //    with V4's real 2D [32, 32] block scales (`[(groups*N)/32, K/32]`), including real
    //    `indexer.wq_b` [4096, 1280] / scale [128, 40] shape, plus 1D rowwise scale mode & subnormal e==0.
    for &(groups, rows, k_mx, n_mx, scale_row_block) in &[
        (1usize, 1usize, 512usize, 128usize, 32usize),
        (1, 14, 512, 128, 32),
        (1, 4, 1280, 4096, 32), // exact V4 `indexer.wq_b` weight [4096, 1280], scale [128, 40]
        (4, 6, 256, 64, 32),    // 4-group batched drafter `wo_a` with 2D [32, 32] scales
        (1, 4, 256, 64, 1),     // explicit 1D rowwise `[N, K/32]` fallback mode
    ] {
        let x = rng.bf16_vec(rows * groups * k_mx, 0.5);
        // Generate valid non-NaN E4M3FN bytes (avoid 0x7F and 0xFF).
        let mut w_fp8 = Vec::with_capacity(groups * n_mx * k_mx);
        for _ in 0..(groups * n_mx * k_mx) {
            let mut b = (rng.next_u64() & 0xFF) as u8;
            if (b & 0x7F) == 0x7F {
                b = 0x7E;
            }
            w_fp8.push(b);
        }
        let n_scale_rows = (groups * n_mx) / scale_row_block;
        let k_blocks = k_mx / 32;
        let mut w_scale = Vec::with_capacity(n_scale_rows * k_blocks);
        for i in 0..(n_scale_rows * k_blocks) {
            // Mix exponents around 2^-5..2^2 (122..129) plus subnormal exponent 0 (`2^-127`)!
            let e = if i % 17 == 0 {
                0u8
            } else {
                (122 + (rng.next_u64() % 8)) as u8
            };
            w_scale.push(e);
        }

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_wf = DeviceBuffer::from_slice(&w_fp8).unwrap();
        let d_ws = DeviceBuffer::from_slice(&w_scale).unwrap();
        let d_out = DeviceBuffer::alloc_zeroed(rows * groups * n_mx * 2).unwrap();

        if scale_row_block == 32 && groups == 1 {
            kernels
                .mxfp8_gemv(
                    stream,
                    d_x.as_ptr(),
                    d_wf.as_ptr(),
                    d_ws.as_ptr(),
                    d_out.as_ptr(),
                    rows,
                    k_mx,
                    n_mx,
                )
                .unwrap();
        } else if scale_row_block == 32 {
            kernels
                .mxfp8_bmm(
                    stream,
                    d_x.as_ptr(),
                    d_wf.as_ptr(),
                    d_ws.as_ptr(),
                    d_out.as_ptr(),
                    rows,
                    groups,
                    k_mx,
                    n_mx,
                )
                .unwrap();
        } else {
            kernels
                .mxfp8_bmm_with_scale_block(
                    stream,
                    d_x.as_ptr(),
                    d_wf.as_ptr(),
                    d_ws.as_ptr(),
                    d_out.as_ptr(),
                    rows,
                    groups,
                    k_mx,
                    n_mx,
                    scale_row_block,
                )
                .unwrap();
        }
        stream.sync().unwrap();

        let got: Vec<bf16> = d_out.copy_to_vec(rows * groups * n_mx).unwrap();
        let want = mxfp8_bmm_ref(&x, &w_fp8, &w_scale, rows, groups, k_mx, n_mx, scale_row_block);
        assert_bf16_close(
            &got,
            &want,
            0.03,
            0.01,
            &format!("mxfp8 g={groups} rows={rows} srb={scale_row_block}"),
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_phase3b_optimized_kernels_and_runtime_helpers_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_phase3b_optimized_kernels_and_runtime_helpers_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::new(0, 5120, 1152).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x3b3b_cafe_1234_5678);

    // 1. Multi-CTA split-K `mhc_compute_mixes` (D = 4*1024 = 4096 triggers k_splits=4) across rows=[1,6,12,24,35]
    {
        let h = 1024usize;
        let hc = 4usize;
        let d = hc * h;
        let mix = hc * (hc + 2);
        let hc_fn: Vec<f32> = (0..mix * d).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let hc_scale = [0.4f32, 0.6, 0.5];
        let hc_base: Vec<f32> = (0..mix).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
        let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
        let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

        for &rows in &[1usize, 6, 12, 24, 35] {
            let res = rng.bf16_vec(rows * d, 0.5);
            let d_res = DeviceBuffer::from_slice(&res).unwrap();
            let d_pre = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_post = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_comb = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
            kernels
                .mhc_compute_mixes(
                    stream,
                    d_res.as_ptr(),
                    d_fn.as_ptr(),
                    d_sc.as_ptr(),
                    d_bs.as_ptr(),
                    d_pre.as_ptr(),
                    d_post.as_ptr(),
                    d_comb.as_ptr(),
                    rows,
                    h,
                    hc,
                    1e-20,
                    1e-6,
                    2.0,
                    20,
                )
                .unwrap();
            stream.sync().unwrap();

            let got_pre: Vec<f32> = d_pre.copy_to_vec(rows * hc).unwrap();
            let got_post: Vec<f32> = d_post.copy_to_vec(rows * hc).unwrap();
            let got_comb: Vec<f32> = d_comb.copy_to_vec(rows * hc * hc).unwrap();
            let (want_pre, want_post, want_comb) =
                mhc_compute_mixes_ref(&res, &hc_fn, &hc_scale, &hc_base, rows, h, hc, 1e-20, 1e-6, 2.0, 20);
            for i in 0..got_pre.len() {
                assert!(
                    (got_pre[i] - want_pre[i]).abs() < 1e-4,
                    "mhc splitk pre rows={rows}[{i}]: {} vs {}",
                    got_pre[i],
                    want_pre[i]
                );
                assert!(
                    (got_post[i] - want_post[i]).abs() < 1e-4,
                    "mhc splitk post rows={rows}[{i}]: {} vs {}",
                    got_post[i],
                    want_post[i]
                );
            }
            for i in 0..got_comb.len() {
                assert!(
                    (got_comb[i] - want_comb[i]).abs() < 1e-4,
                    "mhc splitk comb rows={rows}[{i}]: {} vs {}",
                    got_comb[i],
                    want_comb[i]
                );
            }
        }
    }

    // 2. Vectorized `uint4` single-pass `rms_norm` across H = 512, 1280, 5120
    for &h in &[512usize, 1280, 5120] {
        let rows = 6usize;
        let x = rng.bf16_vec(rows * h, 1.0);
        let w = rng.bf16_vec(h, 1.0);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_o = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
        kernels
            .rms_norm(stream, d_x.as_ptr(), d_w.as_ptr(), d_o.as_ptr(), rows, h, 1e-20)
            .unwrap();
        stream.sync().unwrap();
        let got: Vec<bf16> = d_o.copy_to_vec(rows * h).unwrap();
        let mut want = vec![0.0f32; rows * h];
        for r in 0..rows {
            let sq: f64 = (0..h)
                .map(|c| {
                    let v = f64::from(x[r * h + c].to_f32());
                    v * v
                })
                .sum();
            let scale = 1.0f32 / ((sq as f32) / (h as f32) + 1e-20).sqrt();
            for c in 0..h {
                want[r * h + c] = x[r * h + c].to_f32() * scale * w[c].to_f32();
            }
        }
        assert_bf16_close(&got, &want, 2e-2, 1e-2, &format!("rms_norm vec8 H={h}"));
    }

    // 3. Tensor Core `mxfp8_bmm` / `mxfp8_gemv` across rows = [1, 6, 12, 24, 35]
    {
        let groups = 2usize;
        let k = 256usize;
        let n = 64usize;
        let kb = k / 32;
        let w_fp8: Vec<u8> = (0..groups * n * k)
            .map(|i| {
                let codes: [u8; 8] = [0x00, 0x30, 0x38, 0x40, 0x44, 0xb0, 0xb8, 0xc0];
                codes[(i * 7 + 3) % codes.len()]
            })
            .collect();
        let w_scale: Vec<u8> = (0..(groups * n / 32) * kb)
            .map(|i| 125u8 + (i % 5) as u8)
            .collect();
        let d_wf = DeviceBuffer::from_slice(&w_fp8).unwrap();
        let d_ws = DeviceBuffer::from_slice(&w_scale).unwrap();

        for &rows in &[1usize, 6, 12, 24, 35] {
            let x = rng.bf16_vec(rows * groups * k, 0.5);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_o = DeviceBuffer::alloc_zeroed(rows * groups * n * 2).unwrap();
            kernels
                .mxfp8_bmm(stream, d_x.as_ptr(), d_wf.as_ptr(), d_ws.as_ptr(), d_o.as_ptr(), rows, groups, k, n)
                .unwrap();
            stream.sync().unwrap();
            let got: Vec<bf16> = d_o.copy_to_vec(rows * groups * n).unwrap();
            let want = mxfp8_bmm_ref(&x, &w_fp8, &w_scale, rows, groups, k, n, 32);
            assert_bf16_close(&got, &want, 5e-2, 2e-2, &format!("mxfp8_bmm MMA rows={rows}"));
        }
    }

    // 4. Tensor Core `bf16_row_gemv` (small-N split-K N=32 + full-N N=384) & fused `router_topk` rows=[1,6,12,24,35]
    {
        let k = 512usize;
        for &n in &[32usize, 384usize] {
            let w = rng.bf16_vec(n * k, 0.35);
            let d_w = DeviceBuffer::from_slice(&w).unwrap();
            for &rows in &[1usize, 6, 12, 24, 35] {
                let x = rng.bf16_vec(rows * k, 0.35);
                let d_x = DeviceBuffer::from_slice(&x).unwrap();
                let d_o = DeviceBuffer::alloc_zeroed(rows * n * 4).unwrap();
                kernels
                    .bf16_row_gemv(stream, d_x.as_ptr(), d_w.as_ptr(), d_o.as_ptr(), rows, k, n, true)
                    .unwrap();
                stream.sync().unwrap();
                let got: Vec<f32> = d_o.copy_to_vec(rows * n).unwrap();
                let mut want = vec![0.0f32; rows * n];
                for r in 0..rows {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for j in 0..k {
                            acc += x[r * k + j].to_f32() * w[c * k + j].to_f32();
                        }
                        want[r * n + c] = acc;
                    }
                }
                for (i, (&g, &r)) in got.iter().zip(want.iter()).enumerate() {
                    let tol = 1e-3f32.max(r.abs() * 1e-3);
                    assert!(
                        (g - r).abs() <= tol,
                        "bf16_row_gemv MMA n={n} rows={rows}[{i}]: {g} vs {r}"
                    );
                }
            }
        }

        let n_exp = 384usize;
        let w = rng.bf16_vec(n_exp * k, 0.3);
        let bias: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_b = DeviceBuffer::from_slice(&bias).unwrap();
        for &rows in &[1usize, 6, 12, 24, 35] {
            let x = rng.bf16_vec(rows * k, 0.3);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_ids = DeviceBuffer::alloc_zeroed(rows * 6 * 4).unwrap();
            let d_wts = DeviceBuffer::alloc_zeroed(rows * 6 * 4).unwrap();
            kernels
                .router_topk(
                    stream,
                    d_x.as_ptr(),
                    d_w.as_ptr(),
                    d_b.as_ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_ids.as_ptr(),
                    d_wts.as_ptr(),
                    rows,
                    n_exp,
                    k,
                    6,
                    1.5,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_ids: Vec<i32> = d_ids.copy_to_vec(rows * 6).unwrap();
            let got_wts: Vec<f32> = d_wts.copy_to_vec(rows * 6).unwrap();
            let (want_ids, want_wts) =
                router_topk_ref(&x, &w, &bias, None, None, DEFAULT_IMAGE_SENTINEL_LO, rows, n_exp, k, 6, 1.5);
            assert_eq!(got_ids, want_ids, "router_topk MMA rows={rows} ids mismatch");
            for (i, (&g, &r)) in got_wts.iter().zip(want_wts.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "router_topk MMA rows={rows} w[{i}]: {g} vs {r}"
                );
            }
        }
    }

    // 6. `#95` Runtime helpers via `Exl3Kernels` trait: `bf16_add_inplace`, `mhc_stream_mean_pack`, `bf16_add_row_reduce_lse`
    {
        let trait_obj: &dyn Exl3Kernels = &kernels;

        // 6a. `bf16_add_inplace`
        let a = rng.bf16_vec(1024, 1.0);
        let b = rng.bf16_vec(1024, 1.0);
        let d_a = DeviceBuffer::from_slice(&a).unwrap();
        let d_b = DeviceBuffer::from_slice(&b).unwrap();
        trait_obj.bf16_add_inplace(stream, d_a.as_ptr(), d_b.as_ptr(), 1024).unwrap();
        stream.sync().unwrap();
        let got_add: Vec<bf16> = d_a.copy_to_vec(1024).unwrap();
        let want_add: Vec<f32> = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| bf16::from_f32(x.to_f32() + y.to_f32()).to_f32())
            .collect();
        assert_bf16_close(&got_add, &want_add, 1e-4, 1e-4, "trait bf16_add_inplace");

        // 6b. `mhc_stream_mean_pack` across 3 taps (L37..39)
        let rows = 4usize;
        let hc = 4usize;
        let h = 256usize;
        let num_taps = 3usize;
        let d_dst = DeviceBuffer::alloc_zeroed(rows * num_taps * h * 2).unwrap();
        let mut expected = vec![0.0f32; rows * num_taps * h];
        for tap_idx in 0..num_taps {
            let res = rng.bf16_vec(rows * hc * h, 1.0);
            let d_res = DeviceBuffer::from_slice(&res).unwrap();
            trait_obj
                .mhc_stream_mean_pack(stream, d_res.as_ptr(), d_dst.as_ptr(), rows, hc, h, tap_idx, num_taps)
                .unwrap();
            for r in 0..rows {
                for c in 0..h {
                    let mut sum = 0.0f32;
                    for m in 0..hc {
                        sum += res[(r * hc + m) * h + c].to_f32();
                    }
                    expected[r * (num_taps * h) + tap_idx * h + c] =
                        bf16::from_f32(sum / hc as f32).to_f32();
                }
            }
        }
        stream.sync().unwrap();
        let got_pack: Vec<bf16> = d_dst.copy_to_vec(rows * num_taps * h).unwrap();
        assert_bf16_close(&got_pack, &expected, 1e-4, 1e-4, "trait mhc_stream_mean_pack");

        // 6c. `bf16_add_row_reduce_lse` (with bias, with NULL bias, + lowest-index tie-break & vocab_offset)
        let cols = 1024usize;
        let vocab_offset = 64640usize;
        let mut base = rng.bf16_vec(rows * cols, 2.0);
        let mut bias = rng.bf16_vec(rows * cols, 1.0);
        // Row 0 tie-break test: set cols 17 and 513 to identical max value 9.5 + 0.5 = 10.0
        base[17] = bf16::from_f32(9.5);
        bias[17] = bf16::from_f32(0.5);
        base[513] = bf16::from_f32(9.5);
        bias[513] = bf16::from_f32(0.5);

        let d_base = DeviceBuffer::from_slice(&base).unwrap();
        let d_bias = DeviceBuffer::from_slice(&bias).unwrap();
        let d_arg = DeviceBuffer::alloc_zeroed(rows * 4).unwrap();
        let d_max = DeviceBuffer::alloc_zeroed(rows * 4).unwrap();
        let d_lse = DeviceBuffer::alloc_zeroed(rows * 4).unwrap();

        trait_obj
            .bf16_add_row_reduce_lse(
                stream,
                d_base.as_ptr(),
                d_bias.as_ptr(),
                d_arg.as_ptr(),
                d_max.as_ptr(),
                d_lse.as_ptr(),
                rows,
                cols,
                vocab_offset,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_arg: Vec<i32> = d_arg.copy_to_vec(rows).unwrap();
        let got_max: Vec<f32> = d_max.copy_to_vec(rows).unwrap();
        let got_lse: Vec<f32> = d_lse.copy_to_vec(rows).unwrap();
        assert_eq!(got_arg[0], (vocab_offset + 17) as i32, "lowest-index tie-break failed");
        for r in 0..rows {
            let mut m = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for c in 0..cols {
                let v = base[r * cols + c].to_f32() + bias[r * cols + c].to_f32();
                if v > m {
                    m = v;
                    best_i = c;
                }
            }
            let sum_e: f32 = (0..cols)
                .map(|c| ((base[r * cols + c].to_f32() + bias[r * cols + c].to_f32()) - m).exp())
                .sum();
            let lse = m + sum_e.ln();
            assert_eq!(got_arg[r], (vocab_offset + best_i) as i32, "lse argmax row {r}");
            assert!((got_max[r] - m).abs() < 1e-4, "lse max row {r}: {} vs {m}", got_max[r]);
            assert!((got_lse[r] - lse).abs() < 1e-3, "lse val row {r}: {} vs {lse}", got_lse[r]);
        }

        // Also verify NULL bias path
        trait_obj
            .bf16_add_row_reduce_lse(
                stream,
                d_base.as_ptr(),
                DevicePtr::NULL,
                d_arg.as_ptr(),
                d_max.as_ptr(),
                d_lse.as_ptr(),
                rows,
                cols,
                0,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_arg_nb: Vec<i32> = d_arg.copy_to_vec(rows).unwrap();
        assert_eq!(got_arg_nb[0], 17, "null-bias lowest-index tie-break failed");
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_phase3c_prefill_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_phase3c_prefill_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::new(0, 1024, 256).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x3c3c_beef_9876_5432);

    // 2. Routed + Shared MoE prefill (`rows = 64` & `rows = 160` -> multi-run hot experts > 32 tokens,
    //    empty experts, mixed K=2..5, padding mask, cuBLAS shared expert, + CUDA graph capture/replay).
    {
        let num_experts = 10usize;
        let total_e = num_experts + 1; // slot 10 = shared expert
        let hidden = 256usize;
        let inter = 128usize;
        let ks_gu = [2usize, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5];
        let ks_d = [3usize, 4, 5, 2, 3, 4, 5, 2, 4, 5, 5];

        struct Exp {
            w1: Vec<i16>,
            w3: Vec<i16>,
            w2: Vec<i16>,
            su1: Vec<f16>,
            su3: Vec<f16>,
            sv1: Vec<f16>,
            sv3: Vec<f16>,
            d_su: Vec<f16>,
            d_sv: Vec<f16>,
            kgu: usize,
            kd: usize,
        }
        let mut exps = Vec::with_capacity(total_e);
        let mut w13_bytes: Vec<u8> = Vec::new();
        let mut w2_bytes: Vec<u8> = Vec::new();
        let mut off1 = Vec::with_capacity(total_e);
        let mut off3 = Vec::with_capacity(total_e);
        let mut off2 = Vec::with_capacity(total_e);
        let mut kgu_v = Vec::with_capacity(total_e);
        let mut kd_v = Vec::with_capacity(total_e);
        let mut gu_suh = Vec::new();
        let mut gu_svh = Vec::new();
        let mut d_suh = Vec::new();
        let mut d_svh = Vec::new();
        let align256 = |buf: &mut Vec<u8>| {
            while buf.len() % 256 != 0 {
                buf.push(0);
            }
        };
        for p in 0..total_e {
            let kgu = ks_gu[p];
            let kd = ks_d[p];
            let w1 = rng.trellis_vec(hidden, inter, kgu);
            let w3 = rng.trellis_vec(hidden, inter, kgu);
            let w2 = rng.trellis_vec(inter, hidden, kd);
            let su1 = rng.f16_vec(hidden, 0.5);
            let su3 = rng.f16_vec(hidden, 0.5);
            let sv1 = rng.f16_vec(inter, 0.5);
            let sv3 = rng.f16_vec(inter, 0.5);
            let dsu = rng.f16_vec(inter, 0.5);
            let dsv = rng.f16_vec(hidden, 0.5);

            align256(&mut w13_bytes);
            off1.push(w13_bytes.len() as i64);
            for &v in &w1 {
                w13_bytes.extend_from_slice(&v.to_le_bytes());
            }
            align256(&mut w13_bytes);
            off3.push(w13_bytes.len() as i64);
            for &v in &w3 {
                w13_bytes.extend_from_slice(&v.to_le_bytes());
            }
            align256(&mut w2_bytes);
            off2.push(w2_bytes.len() as i64);
            for &v in &w2 {
                w2_bytes.extend_from_slice(&v.to_le_bytes());
            }
            kgu_v.push(kgu as i32);
            kd_v.push(kd as i32);
            gu_suh.extend_from_slice(&su1);
            gu_suh.extend_from_slice(&su3);
            gu_svh.extend_from_slice(&sv1);
            gu_svh.extend_from_slice(&sv3);
            d_suh.extend_from_slice(&dsu);
            d_svh.extend_from_slice(&dsv);
            exps.push(Exp { w1, w3, w2, su1, su3, sv1, sv3, d_su: dsu, d_sv: dsv, kgu, kd });
        }

        let d_w13 = DeviceBuffer::from_bytes(&w13_bytes).unwrap();
        let d_w2 = DeviceBuffer::from_bytes(&w2_bytes).unwrap();
        let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
        let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
        let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
        let d_kgu = DeviceBuffer::from_slice(&kgu_v).unwrap();
        let d_kd = DeviceBuffer::from_slice(&kd_v).unwrap();
        let d_gu_suh = DeviceBuffer::from_slice(&gu_suh).unwrap();
        let d_gu_svh = DeviceBuffer::from_slice(&gu_svh).unwrap();
        let d_d_suh = DeviceBuffer::from_slice(&d_suh).unwrap();
        let d_d_svh = DeviceBuffer::from_slice(&d_svh).unwrap();

        let bank = MoeBankView {
            w13_trellis: d_w13.as_ptr(),
            w2_trellis: d_w2.as_ptr(),
            off1: d_off1.as_ptr(),
            off3: d_off3.as_ptr(),
            off2: d_off2.as_ptr(),
            k_gu: d_kgu.as_ptr(),
            k_d: d_kd.as_ptr(),
            gu_suh: d_gu_suh.as_ptr(),
            gu_svh: d_gu_svh.as_ptr(),
            d_suh: d_d_suh.as_ptr(),
            d_svh: d_d_svh.as_ptr(),
            perm: DevicePtr::NULL,
            num_experts,
            hidden,
            inter_local: inter,
            has_shared_slot: true,
        };

        // rows=96, topk=6 -> 576 slots (exceeds MAX_DECODE_SLOTS=256), hot experts 0..1 get 96 tokens
        // (3x PREFILL_RX=32 runs -> tests multi-run L2 path), experts 8..9 stay EMPTY, rows 94..95 padded!
        let rows = 96usize;
        let topk = 6usize;
        let limit = 10.0f32;
        let x = rng.bf16_vec(rows * hidden, 0.35);
        let mut ids = Vec::with_capacity(rows * topk);
        let mut wts = Vec::with_capacity(rows * topk);
        let mut pad = vec![0u8; rows];
        pad[94] = 1;
        pad[95] = 1;
        for r in 0..rows {
            // Experts 0, 1 always hot (94 tokens = 3 runs!); experts 2..7 mixed; 8..9 completely empty!
            let base = [0i32, 1, (2 + (r % 6)) as i32, (2 + ((r + 1) % 6)) as i32, (2 + ((r + 2) % 6)) as i32, (2 + ((r + 3) % 6)) as i32];
            ids.extend_from_slice(&base);
            for j in 0..topk {
                wts.push(0.12 + 0.03 * j as f32);
            }
        }
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
        let d_wts = DeviceBuffer::from_slice(&wts).unwrap();
        let d_pad = DeviceBuffer::from_slice(&pad).unwrap();
        let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

        // Warmup + CUDA graph capture/replay of MoE prefill (incl. cuBLAS shared expert + PDL routed experts)
        kernels
            .moe_prep_and_grouped_pipe_full(
                stream, d_x.as_ptr(), d_ids.as_ptr(), d_wts.as_ptr(), DevicePtr::NULL, d_pad.as_ptr(),
                &bank, d_out.as_ptr(), rows, topk, limit, false, false, 0x3c, 0x3c,
            )
            .unwrap();
        stream.sync().unwrap();

        stream.begin_capture().unwrap();
        kernels
            .moe_prep_and_grouped_pipe_full(
                stream, d_x.as_ptr(), d_ids.as_ptr(), d_wts.as_ptr(), DevicePtr::NULL, d_pad.as_ptr(),
                &bank, d_out.as_ptr(), rows, topk, limit, false, false, 0x3c, 0x3c,
            )
            .unwrap();
        let exec = stream.end_capture_instantiate().unwrap();
        d_out.zero_async(stream).unwrap();
        exec.launch(stream).unwrap();
        stream.sync().unwrap();
        exec.destroy().unwrap();

        let got: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();
        // Verify padded rows 94..95 are strictly zero
        for r in [94usize, 95] {
            assert!(
                got[r * hidden..(r + 1) * hidden].iter().all(|v| v.to_f32() == 0.0),
                "MoE prefill padded row {r} must be zero"
            );
        }
        // Check exact CPU parity on sample rows across all runs (r=0, 17, 35, 63, 93)
        for &r in &[0usize, 17, 35, 63, 93] {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut want_r = vec![0.0f32; hidden];
            for j in 0..=topk {
                let (p, wgt) = if j == topk {
                    (num_experts, 1.0f32)
                } else {
                    (ids[r * topk + j] as usize, wts[r * topk + j])
                };
                let e = &exps[p];
                let g = exl3_linear_ref(xr, 1, &e.w1, &e.su1, &e.sv1, hidden, inter, e.kgu);
                let u = exl3_linear_ref(xr, 1, &e.w3, &e.su3, &e.sv3, hidden, inter, e.kgu);
                let mut act = vec![bf16::ZERO; inter];
                for c in 0..inter {
                    let gv = g[c].min(limit);
                    let uv = u[c].clamp(-limit, limit);
                    act[c] = bf16::from_f32((gv / (1.0 + (-gv).exp())) * uv);
                }
                let y = exl3_linear_ref(&act, 1, &e.w2, &e.d_su, &e.d_sv, inter, hidden, e.kd);
                for c in 0..hidden {
                    want_r[c] += wgt * y[c];
                }
            }
            assert_bf16_close(
                &got[r * hidden..(r + 1) * hidden],
                &want_r,
                0.15,
                0.03,
                &format!("prefill MoE+shared rows={rows} r={r}"),
            );
        }
    }

    // 3. Prefill BF16 GEMM (`rows = 64, 512`), `router_topk` (`rows = 64, 512`, `topk=6` unrolled),
    //    MXFP8 GEMV/BMM (`rows = 64, 512`), `mhc_compute_mixes`, and `mhc_post_collapse_norm` (`rows = 512`)!
    for &rows in &[64usize, 512] {
        // 3a. BF16 GEMM (cuBLAS CUBLAS_COMPUTE_32F)
        let k = 256usize;
        let n = 128usize;
        let x = rng.bf16_vec(rows * k, 0.4);
        let w = rng.bf16_vec(n * k, 0.4);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_o = DeviceBuffer::alloc_zeroed(rows * n * 2).unwrap();
        kernels
            .bf16_row_gemv(stream, d_x.as_ptr(), d_w.as_ptr(), d_o.as_ptr(), rows, k, n, false)
            .unwrap();
        stream.sync().unwrap();
        let got: Vec<bf16> = d_o.copy_to_vec(rows * n).unwrap();
        for &r in &[0usize, rows / 2, rows - 1] {
            let mut want_r = vec![0.0f32; n];
            for c in 0..n {
                let mut s = 0.0f32;
                for j in 0..k {
                    s += x[r * k + j].to_f32() * w[c * k + j].to_f32();
                }
                want_r[c] = s;
            }
            assert_bf16_close(
                &got[r * n..(r + 1) * n],
                &want_r,
                0.02,
                0.01,
                &format!("prefill bf16_row_gemv rows={rows} r={r}"),
            );
        }

        // 3b. Router topk=6 (`rows = 64, 512`) with `bias_vl` image sentinel on row 3
        let ne = 64usize;
        let rw = rng.bf16_vec(ne * k, 0.3);
        let rb: Vec<f32> = (0..ne).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let rb_vl: Vec<f32> = (0..ne).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let mut tids = vec![100i64; rows];
        tids[3] = DEFAULT_IMAGE_SENTINEL_LO + 2;
        let d_rw = DeviceBuffer::from_slice(&rw).unwrap();
        let d_rb = DeviceBuffer::from_slice(&rb).unwrap();
        let d_rbvl = DeviceBuffer::from_slice(&rb_vl).unwrap();
        let d_tids = DeviceBuffer::from_slice(&tids).unwrap();
        let d_oids = DeviceBuffer::alloc_zeroed(rows * 6 * 4).unwrap();
        let d_owts = DeviceBuffer::alloc_zeroed(rows * 6 * 4).unwrap();
        kernels
            .router_topk(
                stream, d_x.as_ptr(), d_rw.as_ptr(), d_rb.as_ptr(), d_rbvl.as_ptr(), d_tids.as_ptr(),
                d_oids.as_ptr(), d_owts.as_ptr(), rows, ne, k, 6, 1.5,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_ids: Vec<i32> = d_oids.copy_to_vec(rows * 6).unwrap();
        let got_wts: Vec<f32> = d_owts.copy_to_vec(rows * 6).unwrap();
        let (want_ids, want_wts) = router_topk_ref(
            &x, &rw, &rb, Some(&rb_vl), Some(&tids), DEFAULT_IMAGE_SENTINEL_LO, rows, ne, k, 6, 1.5,
        );
        assert_eq!(got_ids, want_ids, "prefill router_topk ids rows={rows}");
        for (i, (&g, &w)) in got_wts.iter().zip(want_wts.iter()).enumerate() {
            assert!((g - w).abs() < 2e-3, "prefill router_topk w rows={rows}[{i}]: {g} vs {w}");
        }

        // 3c. MXFP8 BMM (4 groups, 2D [32,32] scales) at rows=64 & 512
        let groups = 4usize;
        let km = 128usize;
        let nm = 64usize;
        let xm = rng.bf16_vec(rows * groups * km, 0.4);
        let mut wf = Vec::with_capacity(groups * nm * km);
        for _ in 0..(groups * nm * km) {
            let mut b = (rng.next_u64() & 0xFF) as u8;
            if (b & 0x7F) == 0x7F {
                b = 0x7E;
            }
            wf.push(b);
        }
        let ws: Vec<u8> = (0..(groups * nm / 32) * (km / 32))
            .map(|i| if i % 13 == 0 { 0u8 } else { (123 + (rng.next_u64() % 6)) as u8 })
            .collect();
        let d_xm = DeviceBuffer::from_slice(&xm).unwrap();
        let d_wf = DeviceBuffer::from_slice(&wf).unwrap();
        let d_ws = DeviceBuffer::from_slice(&ws).unwrap();
        let d_om = DeviceBuffer::alloc_zeroed(rows * groups * nm * 2).unwrap();
        kernels
            .mxfp8_bmm(stream, d_xm.as_ptr(), d_wf.as_ptr(), d_ws.as_ptr(), d_om.as_ptr(), rows, groups, km, nm)
            .unwrap();
        stream.sync().unwrap();
        let got_m: Vec<bf16> = d_om.copy_to_vec(rows * groups * nm).unwrap();
        let want_m = mxfp8_bmm_ref(&xm, &wf, &ws, rows, groups, km, nm, 32);
        assert_bf16_close(&got_m, &want_m, 0.03, 0.015, &format!("prefill mxfp8_bmm rows={rows}"));

        // 3d. mHC `mhc_compute_mixes_prefill_kernel` & `mhc_post_collapse_prefill_vec8_kernel`
        let h_mhc = 256usize;
        let hc = 4usize;
        let d_mhc = hc * h_mhc;
        let mix_sz = hc * (hc + 2);
        let res = rng.bf16_vec(rows * d_mhc, 0.5);
        let hc_fn: Vec<f32> = (0..mix_sz * d_mhc).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let hc_sc = [0.4f32, 0.6, 0.5];
        let hc_bs: Vec<f32> = (0..mix_sz).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
        let d_sc = DeviceBuffer::from_slice(&hc_sc).unwrap();
        let d_bs = DeviceBuffer::from_slice(&hc_bs).unwrap();
        let d_pre = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        kernels
            .mhc_compute_mixes(
                stream, d_res.as_ptr(), d_fn.as_ptr(), d_sc.as_ptr(), d_bs.as_ptr(),
                d_pre.as_ptr(), d_post.as_ptr(), d_comb.as_ptr(), rows, h_mhc, hc, 1e-20, 1e-6, 2.0, 20,
            )
            .unwrap();

        let x_mhc = rng.bf16_vec(rows * h_mhc, 0.5);
        let nw_mhc = rng.bf16_vec(h_mhc, 1.0);
        let d_xmhc = DeviceBuffer::from_slice(&x_mhc).unwrap();
        let d_nwmhc = DeviceBuffer::from_slice(&nw_mhc).unwrap();
        let d_rout = DeviceBuffer::alloc_zeroed(rows * d_mhc * 2).unwrap();
        let d_lin = DeviceBuffer::alloc_zeroed(rows * h_mhc * 2).unwrap();
        kernels
            .mhc_post_collapse_norm(
                stream, d_xmhc.as_ptr(), d_res.as_ptr(), d_comb.as_ptr(), d_post.as_ptr(), d_pre.as_ptr(),
                d_nwmhc.as_ptr(), d_rout.as_ptr(), d_lin.as_ptr(), rows, h_mhc, 1e-20,
            )
            .unwrap();
        stream.sync().unwrap();

        let got_pre: Vec<f32> = d_pre.copy_to_vec(rows * hc).unwrap();
        let got_post: Vec<f32> = d_post.copy_to_vec(rows * hc).unwrap();
        let got_comb: Vec<f32> = d_comb.copy_to_vec(rows * hc * hc).unwrap();
        let (want_pre, want_post, want_comb) =
            mhc_compute_mixes_ref(&res, &hc_fn, &hc_sc, &hc_bs, rows, h_mhc, hc, 1e-20, 1e-6, 2.0, 20);
        for i in 0..want_pre.len() {
            assert!((got_pre[i] - want_pre[i]).abs() < 1e-4, "prefill mhc pre rows={rows}[{i}]");
            assert!((got_post[i] - want_post[i]).abs() < 1e-4, "prefill mhc post rows={rows}[{i}]");
        }
        for i in 0..want_comb.len() {
            assert!((got_comb[i] - want_comb[i]).abs() < 1e-4, "prefill mhc comb rows={rows}[{i}]");
        }

        let got_rout: Vec<bf16> = d_rout.copy_to_vec(rows * d_mhc).unwrap();
        let got_lin: Vec<bf16> = d_lin.copy_to_vec(rows * h_mhc).unwrap();
        let (want_rout, want_lin) = mhc_post_collapse_norm_ref(
            &x_mhc, &res, &want_comb, &want_post, &want_pre, &nw_mhc, rows, h_mhc, 1e-20,
        );
        let want_rout_f32: Vec<f32> = want_rout.iter().map(|v| v.to_f32()).collect();
        let want_lin_f32: Vec<f32> = want_lin.iter().map(|v| v.to_f32()).collect();
        assert_bf16_close(&got_rout, &want_rout_f32, 0.02, 0.01, &format!("prefill mhc rout rows={rows}"));
        assert_bf16_close(&got_lin, &want_lin_f32, 0.02, 0.01, &format!("prefill mhc lin rows={rows}"));
    }

    // 4. Hardening regression (`#140`): small-workspace caller (`dense_ws_floats = 1024`, too small for
    //    cuBLAS shared-expert workspace) with `rows = 1800, topk = 6, shared = 1` (`1800 * 7 = 12,600 >
    //    MAX_PREFILL_SLOTS = 12,288`) must detect `shared_ws_bytes` capacity up front, set `eff_kp = 7`
    //    (`chunk_rows = 1755`), run safely across 2 chunks (`1755 + 45`) with zero OOB, and match CPU ref!
    {
        let hidden = 256usize;
        let inter = 128usize;
        let num_experts = 8usize;
        let topk = 6usize;
        let rows = 1800usize;
        let limit = 10.0f32;
        let tiny_kernels =
            CudaExl3Kernels::with_workspace(0, hidden, inter, 1024, DEFAULT_IMAGE_SENTINEL_LO).unwrap();

        struct TinyExp {
            kgu: usize,
            kd: usize,
            w1: Vec<i16>,
            w3: Vec<i16>,
            w2: Vec<i16>,
            su1: Vec<f16>,
            su3: Vec<f16>,
            sv1: Vec<f16>,
            sv3: Vec<f16>,
            d_su: Vec<f16>,
            d_sv: Vec<f16>,
        }
        let mut exps = Vec::with_capacity(num_experts + 1);
        let mut w13_words: Vec<i16> = Vec::new();
        let mut w2_words: Vec<i16> = Vec::new();
        let mut off1 = Vec::new();
        let mut off3 = Vec::new();
        let mut off2 = Vec::new();
        let mut k_gu_v = Vec::new();
        let mut k_d_v = Vec::new();
        let mut gu_suh = Vec::new();
        let mut gu_svh = Vec::new();
        let mut d_suh = Vec::new();
        let mut d_svh = Vec::new();
        for p in 0..=num_experts {
            let kgu = if p == num_experts { 5 } else { 3 + (p % 2) };
            let kd = if p == num_experts { 5 } else { 3 + (p % 2) };
            let w1 = rng.trellis_vec(hidden, inter, kgu);
            let w3 = rng.trellis_vec(hidden, inter, kgu);
            let w2 = rng.trellis_vec(inter, hidden, kd);
            let su1 = rng.f16_vec(hidden, 1.0);
            let su3 = rng.f16_vec(hidden, 1.0);
            let sv1 = rng.f16_vec(inter, 0.5);
            let sv3 = rng.f16_vec(inter, 0.5);
            let dsu = rng.f16_vec(inter, 1.0);
            let dsv = rng.f16_vec(hidden, 0.5);
            off1.push((w13_words.len() * 2) as i64);
            w13_words.extend_from_slice(&w1);
            off3.push((w13_words.len() * 2) as i64);
            w13_words.extend_from_slice(&w3);
            off2.push((w2_words.len() * 2) as i64);
            w2_words.extend_from_slice(&w2);
            k_gu_v.push(kgu as i32);
            k_d_v.push(kd as i32);
            gu_suh.extend_from_slice(&su1);
            gu_suh.extend_from_slice(&su3);
            gu_svh.extend_from_slice(&sv1);
            gu_svh.extend_from_slice(&sv3);
            d_suh.extend_from_slice(&dsu);
            d_svh.extend_from_slice(&dsv);
            exps.push(TinyExp {
                kgu,
                kd,
                w1,
                w3,
                w2,
                su1,
                su3,
                sv1,
                sv3,
                d_su: dsu,
                d_sv: dsv,
            });
        }
        let d_w13 = DeviceBuffer::from_slice(&w13_words).unwrap();
        let d_w2 = DeviceBuffer::from_slice(&w2_words).unwrap();
        let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
        let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
        let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
        let d_kgu = DeviceBuffer::from_slice(&k_gu_v).unwrap();
        let d_kd = DeviceBuffer::from_slice(&k_d_v).unwrap();
        let d_gusuh = DeviceBuffer::from_slice(&gu_suh).unwrap();
        let d_gusvh = DeviceBuffer::from_slice(&gu_svh).unwrap();
        let d_dsuh = DeviceBuffer::from_slice(&d_suh).unwrap();
        let d_dsvh = DeviceBuffer::from_slice(&d_svh).unwrap();
        let bank = MoeBankView {
            w13_trellis: d_w13.as_ptr(),
            w2_trellis: d_w2.as_ptr(),
            off1: d_off1.as_ptr(),
            off3: d_off3.as_ptr(),
            off2: d_off2.as_ptr(),
            k_gu: d_kgu.as_ptr(),
            k_d: d_kd.as_ptr(),
            gu_suh: d_gusuh.as_ptr(),
            gu_svh: d_gusvh.as_ptr(),
            d_suh: d_dsuh.as_ptr(),
            d_svh: d_dsvh.as_ptr(),
            perm: DevicePtr::NULL,
            num_experts,
            hidden,
            inter_local: inter,
            has_shared_slot: true,
        };

        let x = rng.bf16_vec(rows * hidden, 0.35);
        let mut ids = Vec::with_capacity(rows * topk);
        let mut wts = Vec::with_capacity(rows * topk);
        for r in 0..rows {
            for j in 0..topk {
                ids.push(((r + j) % num_experts) as i32);
                wts.push(0.15 + 0.02 * j as f32);
            }
        }
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
        let d_wts = DeviceBuffer::from_slice(&wts).unwrap();
        let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

        tiny_kernels
            .moe_prep_and_grouped_pipe_full(
                stream,
                d_x.as_ptr(),
                d_ids.as_ptr(),
                d_wts.as_ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                &bank,
                                d_out.as_ptr(),
                rows,
                topk,
                limit,
                false,
                false,
                0x3c,
                0x3c,
            )
            .unwrap();
        stream.sync().unwrap();

        let got: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();
        // Verify rows spanning both chunks (chunk 0: 0..1754, chunk 1: 1755..1799)
        for &r in &[0usize, 1754, 1755, 1799] {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let mut want_r = vec![0.0f32; hidden];
            for j in 0..=topk {
                let (p, wgt) = if j == topk {
                    (num_experts, 1.0f32)
                } else {
                    (ids[r * topk + j] as usize, wts[r * topk + j])
                };
                let e = &exps[p];
                let g = exl3_linear_ref(xr, 1, &e.w1, &e.su1, &e.sv1, hidden, inter, e.kgu);
                let u = exl3_linear_ref(xr, 1, &e.w3, &e.su3, &e.sv3, hidden, inter, e.kgu);
                let mut act = vec![bf16::ZERO; inter];
                for c in 0..inter {
                    let gv = g[c].min(limit);
                    let uv = u[c].clamp(-limit, limit);
                    act[c] = bf16::from_f32((gv / (1.0 + (-gv).exp())) * uv);
                }
                let y = exl3_linear_ref(&act, 1, &e.w2, &e.d_su, &e.d_sv, inter, hidden, e.kd);
                for c in 0..hidden {
                    want_r[c] += wgt * y[c];
                }
            }
            assert_bf16_close(
                &got[r * hidden..(r + 1) * hidden],
                &want_r,
                0.15,
                0.03,
                &format!("small-ws fallback MoE+shared rows={rows} r={r}"),
            );
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_decode_speedups_graph_and_edge_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_decode_speedups_graph_and_edge_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::new(0, 2048, 256).expect("kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x00DE_C0DE_5678_9ABC);

    // 1. Split-K=2 double-buffered `router_topk` (hidden=1024) with `bias_vl` sentinels + NaN + CUDA graph replay.
    {
        let hidden = 1024usize;
        let num_experts = 384usize;
        let topk = 6usize;
        let scale = 1.5f32;
        let w = rng.bf16_vec(num_experts * hidden, 0.25);
        let mut bias: Vec<f32> = (0..num_experts).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        bias[0] = f32::NAN;
        let bias_vl: Vec<f32> = (0..num_experts)
            .map(|i| if (20..26).contains(&i) { 40.0 } else { -1.0 })
            .collect();
        let d_w = DeviceBuffer::from_slice(&w).unwrap();
        let d_b = DeviceBuffer::from_slice(&bias).unwrap();
        let d_bvl = DeviceBuffer::from_slice(&bias_vl).unwrap();

        for &rows in &[1usize, 4, 6, 8, 12, 24] {
            let x = rng.bf16_vec(rows * hidden, 0.25);
            let tids: Vec<i64> = (0..rows)
                .map(|r| if r % 3 == 1 { DEFAULT_IMAGE_SENTINEL_LO + (r as i64 % 5) } else { 100 + r as i64 })
                .collect();
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_tids = DeviceBuffer::from_slice(&tids).unwrap();
            let d_oids = DeviceBuffer::alloc_zeroed(rows * topk * 4).unwrap();
            let d_ow = DeviceBuffer::alloc_zeroed(rows * topk * 4).unwrap();

            stream.begin_capture().unwrap();
            kernels
                .router_topk(
                    stream,
                    d_x.as_ptr(),
                    d_w.as_ptr(),
                    d_b.as_ptr(),
                    d_bvl.as_ptr(),
                    d_tids.as_ptr(),
                    d_oids.as_ptr(),
                    d_ow.as_ptr(),
                    rows,
                    num_experts,
                    hidden,
                    topk,
                    scale,
                )
                .unwrap();
            let g = stream.end_capture_instantiate().unwrap();
            for _ in 0..3 {
                g.launch(stream).unwrap();
            }
            stream.sync().unwrap();
            g.destroy().unwrap();

            let got_ids: Vec<i32> = d_oids.copy_to_vec(rows * topk).unwrap();
            let got_w: Vec<f32> = d_ow.copy_to_vec(rows * topk).unwrap();
            let (want_ids, want_w) = router_topk_ref(
                &x,
                &w,
                &bias,
                Some(&bias_vl),
                Some(&tids),
                DEFAULT_IMAGE_SENTINEL_LO,
                rows,
                num_experts,
                hidden,
                topk,
                scale,
            );
            assert_eq!(got_ids, want_ids, "split-k router_topk graph ids rows={rows}");
            for (i, (&gv, &wv)) in got_w.iter().zip(want_w.iter()).enumerate() {
                assert!((gv - wv).abs() < 1e-3, "split-k router_topk graph w rows={rows}[{i}]: {gv} vs {wv}");
            }
        }
    }

    // 2. `mhc_compute_mixes` 16-lane warp-parallel Sinkhorn (`STEP256=true` H=512 & `STEP256=false` H=96) + CUDA graph.
    for &h in &[512usize, 96] {
        let hc = 4usize;
        let d = hc * h;
        let hc_fn: Vec<f32> = (0..24 * d).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let hc_sc = [0.3f32, 0.4, 0.5];
        let hc_bs: Vec<f32> = (0..24).map(|i| -0.1 + 0.02 * (i as f32)).collect();
        let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
        let d_sc = DeviceBuffer::from_slice(&hc_sc).unwrap();
        let d_bs = DeviceBuffer::from_slice(&hc_bs).unwrap();

        for &rows in &[1usize, 4, 6, 8, 12, 24] {
            let res = rng.bf16_vec(rows * d, 0.5);
            let d_res = DeviceBuffer::from_slice(&res).unwrap();
            let d_pre = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_post = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_comb = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

            stream.begin_capture().unwrap();
            kernels
                .mhc_compute_mixes(
                    stream,
                    d_res.as_ptr(),
                    d_fn.as_ptr(),
                    d_sc.as_ptr(),
                    d_bs.as_ptr(),
                    d_pre.as_ptr(),
                    d_post.as_ptr(),
                    d_comb.as_ptr(),
                    rows,
                    h,
                    hc,
                    1e-20,
                    1e-6,
                    2.0,
                    20,
                )
                .unwrap();
            let g = stream.end_capture_instantiate().unwrap();
            for _ in 0..3 {
                g.launch(stream).unwrap();
            }
            stream.sync().unwrap();
            g.destroy().unwrap();

            let got_pre: Vec<f32> = d_pre.copy_to_vec(rows * hc).unwrap();
            let got_post: Vec<f32> = d_post.copy_to_vec(rows * hc).unwrap();
            let got_comb: Vec<f32> = d_comb.copy_to_vec(rows * hc * hc).unwrap();
            let (w_pre, w_post, w_comb) =
                mhc_compute_mixes_ref(&res, &hc_fn, &hc_sc, &hc_bs, rows, h, hc, 1e-20, 1e-6, 2.0, 20);
            for (i, (&a, &b)) in got_pre.iter().zip(w_pre.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "mhc warp16 pre h={h} rows={rows}[{i}]: {a} vs {b}");
            }
            for (i, (&a, &b)) in got_post.iter().zip(w_post.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "mhc warp16 post h={h} rows={rows}[{i}]: {a} vs {b}");
            }
            for (i, (&a, &b)) in got_comb.iter().zip(w_comb.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "mhc warp16 comb h={h} rows={rows}[{i}]: {a} vs {b}");
            }
        }
    }

    // 3. `mxfp8_bmm` double-buffered `N_TILE=16, K_STEP=256` with non-256-multiple `K = 160` + CUDA graph.
    {
        let groups = 4usize;
        let k = 160usize; // 5 * 32 -> exercises partial K_STEP=256 tail padding!
        let n = 64usize;
        let w_fp8: Vec<u8> = (0..groups * n * k).map(|_| (rng.next_u64() & 0x77) as u8).collect();
        let w_scale: Vec<u8> = (0..(groups * n / 32) * (k / 32))
            .map(|_| (124 + (rng.next_u64() % 6)) as u8)
            .collect();
        let d_wf = DeviceBuffer::from_slice(&w_fp8).unwrap();
        let d_ws = DeviceBuffer::from_slice(&w_scale).unwrap();

        for &rows in &[1usize, 4, 6, 8, 12, 24] {
            let x = rng.bf16_vec(rows * groups * k, 0.3);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_o = DeviceBuffer::alloc_zeroed(rows * groups * n * 2).unwrap();

            stream.begin_capture().unwrap();
            kernels
                .mxfp8_bmm(stream, d_x.as_ptr(), d_wf.as_ptr(), d_ws.as_ptr(), d_o.as_ptr(), rows, groups, k, n)
                .unwrap();
            let g = stream.end_capture_instantiate().unwrap();
            for _ in 0..2 {
                g.launch(stream).unwrap();
            }
            stream.sync().unwrap();
            g.destroy().unwrap();

            let got: Vec<bf16> = d_o.copy_to_vec(rows * groups * n).unwrap();
            let want = mxfp8_bmm_ref(&x, &w_fp8, &w_scale, rows, groups, k, n, 32);
            assert_bf16_close(&got, &want, 4e-2, 2e-2, &format!("mxfp8_bmm tail-K=160 rows={rows}"));
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_phase4_prefill_mhc_tma_moe_and_flag_graph_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_phase4_prefill_mhc_tma_moe_and_flag_graph_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x4a4a_0004_9876_5432);

    // 1. Prefill `mhc_compute_mixes` (`M_TILE=16` for 33..511, `M_TILE=22` for >=512, exact + tail rows) + CUDA graph.
    {
        let h = 256usize; // D = 1024 (% 256 == 0)
        let hc = 4usize;
        let d = hc * h;
        let mix = hc * (hc + 2);
        let hc_fn: Vec<f32> = (0..mix * d).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let hc_scale = [0.4f32, 0.6, 0.5];
        let hc_base: Vec<f32> = (0..mix).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
        let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
        let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

        for &rows in &[40usize, 256, 512, 530] {
            let res = rng.bf16_vec(rows * d, 0.5);
            let d_res = DeviceBuffer::from_slice(&res).unwrap();
            let d_pre = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_post = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_comb = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

            stream.begin_capture().unwrap();
            kernels
                .mhc_compute_mixes(
                    stream,
                    d_res.as_ptr(),
                    d_fn.as_ptr(),
                    d_sc.as_ptr(),
                    d_bs.as_ptr(),
                    d_pre.as_ptr(),
                    d_post.as_ptr(),
                    d_comb.as_ptr(),
                    rows,
                    h,
                    hc,
                    1e-20,
                    1e-6,
                    2.0,
                    20,
                )
                .unwrap();
            let g = stream.end_capture_instantiate().unwrap();
            for _ in 0..2 {
                g.launch(stream).unwrap();
            }
            stream.sync().unwrap();
            g.destroy().unwrap();

            let got_pre: Vec<f32> = d_pre.copy_to_vec(rows * hc).unwrap();
            let got_post: Vec<f32> = d_post.copy_to_vec(rows * hc).unwrap();
            let got_comb: Vec<f32> = d_comb.copy_to_vec(rows * hc * hc).unwrap();
            let (w_pre, w_post, w_comb) =
                mhc_compute_mixes_ref(&res, &hc_fn, &hc_scale, &hc_base, rows, h, hc, 1e-20, 1e-6, 2.0, 20);
            for (i, (&a, &b)) in got_pre.iter().zip(w_pre.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "prefill mhc pre rows={rows}[{i}]: {a} vs {b}");
            }
            for (i, (&a, &b)) in got_post.iter().zip(w_post.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "prefill mhc post rows={rows}[{i}]: {a} vs {b}");
            }
            for (i, (&a, &b)) in got_comb.iter().zip(w_comb.iter()).enumerate() {
                assert!((a - b).abs() < 1e-4, "prefill mhc comb rows={rows}[{i}]: {a} vs {b}");
            }
        }
    }

    // 2. Real V4 `H = 5120` prefill `mhc_post_collapse_norm` (<320, 2, true, false>), vectorized
    //    `mhc_post_update`, `mhc_broadcast_input`, `mhc_head_collapse`, and `mhc_stream_mean_pack`.
    {
        let rows = 260usize; // > MHC_FAST_MAX_ROWS (256) -> triggers exact H=5120 320-thread prefill kernel!
        let h = 5120usize;
        let hc = 4usize;
        let x = rng.bf16_vec(rows * h, 0.5);
        let res = rng.bf16_vec(rows * hc * h, 0.5);
        let norm_w = rng.bf16_vec(h, 1.0);
        let comb: Vec<f32> = (0..rows * hc * hc).map(|_| rng.next_f32(0.05, 0.45)).collect();
        let post: Vec<f32> = (0..rows * hc).map(|_| rng.next_f32(0.1, 1.8)).collect();
        let pre: Vec<f32> = (0..rows * hc).map(|_| rng.next_f32(0.1, 0.9)).collect();

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
        let d_comb = DeviceBuffer::from_slice(&comb).unwrap();
        let d_post = DeviceBuffer::from_slice(&post).unwrap();
        let d_pre = DeviceBuffer::from_slice(&pre).unwrap();
        let d_rout = DeviceBuffer::alloc_zeroed(rows * hc * h * 2).unwrap();
        let d_lin = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();

        kernels
            .mhc_post_collapse_norm(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                d_rout.as_ptr(),
                d_lin.as_ptr(),
                rows,
                h,
                1e-20,
            )
            .unwrap();
        stream.sync().unwrap();

        let got_rout: Vec<bf16> = d_rout.copy_to_vec(rows * hc * h).unwrap();
        let got_lin: Vec<bf16> = d_lin.copy_to_vec(rows * h).unwrap();
        // Verify sampled rows (first, middle, last) against exact CPU reference.
        for &r in &[0usize, 129, rows - 1] {
            let (w_rout, w_lin) = mhc_post_collapse_norm_ref(
                &x[r * h..(r + 1) * h],
                &res[r * hc * h..(r + 1) * hc * h],
                &comb[r * hc * hc..(r + 1) * hc * hc],
                &post[r * hc..(r + 1) * hc],
                &pre[r * hc..(r + 1) * hc],
                &norm_w,
                1,
                h,
                1e-20,
            );
            let w_rout_f: Vec<f32> = w_rout.iter().map(|v| v.to_f32()).collect();
            let w_lin_f: Vec<f32> = w_lin.iter().map(|v| v.to_f32()).collect();
            assert_bf16_close(
                &got_rout[r * hc * h..(r + 1) * hc * h],
                &w_rout_f,
                1e-2,
                1e-2,
                &format!("mhc_post_collapse H=5120 rout r={r}"),
            );
            assert_bf16_close(
                &got_lin[r * h..(r + 1) * h],
                &w_lin_f,
                2e-2,
                1e-2,
                &format!("mhc_post_collapse H=5120 lin r={r}"),
            );
        }

        // Vectorized `mhc_post_update` at H=5120 (`<320>`) must match `rout` from `mhc_post_collapse_norm`!
        let d_upd = DeviceBuffer::alloc_zeroed(rows * hc * h * 2).unwrap();
        kernels
            .mhc_post_update(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_upd.as_ptr(),
                rows,
                hc,
                h,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_upd: Vec<bf16> = d_upd.copy_to_vec(rows * hc * h).unwrap();
        assert_eq!(got_upd, got_rout, "vectorized mhc_post_update H=5120 bit-exact vs mhc_post_collapse rout");

        // Vectorized `mhc_broadcast_input` at H=5120.
        let b_rows = 8usize;
        let d_bcast = DeviceBuffer::alloc_zeroed(b_rows * hc * h * 2).unwrap();
        kernels
            .mhc_broadcast_input(stream, d_x.as_ptr(), d_bcast.as_ptr(), b_rows, hc, h)
            .unwrap();
        stream.sync().unwrap();
        let got_bcast: Vec<bf16> = d_bcast.copy_to_vec(b_rows * hc * h).unwrap();
        for r in 0..b_rows {
            for m in 0..hc {
                assert_eq!(
                    &got_bcast[(r * hc + m) * h..(r * hc + m + 1) * h],
                    &x[r * h..(r + 1) * h],
                    "mhc_broadcast_input H=5120 r={r} m={m}"
                );
            }
        }

        // Vectorized `mhc_head_collapse` at H=5120.
        let hc_rows = 4usize;
        let head_fn: Vec<f32> = (0..hc * hc * h).map(|_| rng.next_f32(-0.05, 0.05)).collect();
        let head_sc = [0.5f32];
        let head_bs = [-0.1f32, 0.2, 0.0, 0.15];
        let d_hfn = DeviceBuffer::from_slice(&head_fn).unwrap();
        let d_hsc = DeviceBuffer::from_slice(&head_sc).unwrap();
        let d_hbs = DeviceBuffer::from_slice(&head_bs).unwrap();
        let d_hout = DeviceBuffer::alloc_zeroed(hc_rows * h * 2).unwrap();
        kernels
            .mhc_head_collapse(
                stream,
                d_res.as_ptr(),
                d_hfn.as_ptr(),
                d_hsc.as_ptr(),
                d_hbs.as_ptr(),
                d_hout.as_ptr(),
                hc_rows,
                h,
                hc,
                1e-20,
                1e-6,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_hout: Vec<bf16> = d_hout.copy_to_vec(hc_rows * h).unwrap();
        for r in 0..hc_rows {
            let rrow = &res[r * hc * h..(r + 1) * hc * h];
            let d_tot = hc * h;
            let sq: f32 = rrow.iter().map(|&v| f32::from(v) * f32::from(v)).sum();
            let rms = 1.0f32 / (sq / (d_tot as f32) + 1e-20f32).sqrt();
            let mut ws = [0.0f32; 4];
            for m in 0..hc {
                let mut dot = 0.0f32;
                for i in 0..d_tot {
                    dot += f32::from(rrow[i]) * head_fn[m * d_tot + i];
                }
                let vp = dot * rms * head_sc[0] + head_bs[m];
                ws[m] = 1.0 / (1.0 + (-vp).exp()) + 1e-6;
            }
            let mut want = vec![0.0f32; h];
            for c in 0..h {
                let mut s = 0.0f32;
                for m in 0..hc {
                    s += ws[m] * f32::from(rrow[m * h + c]);
                }
                want[c] = s;
            }
            assert_bf16_close(
                &got_hout[r * h..(r + 1) * h],
                &want,
                2e-2,
                1e-2,
                &format!("mhc_head_collapse H=5120 r={r}"),
            );
        }

        // Vectorized `uint4` `mhc_stream_mean_pack` at H=5120.
        let taps = 3usize;
        let d_tap = DeviceBuffer::alloc_zeroed(hc_rows * taps * h * 2).unwrap();
        kernels
            .mhc_stream_mean_pack(stream, d_res.as_ptr(), d_tap.as_ptr(), hc_rows, hc, h, 1, taps)
            .unwrap();
        stream.sync().unwrap();
        let got_tap: Vec<bf16> = d_tap.copy_to_vec(hc_rows * taps * h).unwrap();
        for r in 0..hc_rows {
            let mut want = vec![0.0f32; h];
            for c in 0..h {
                let mut s = 0.0f32;
                for m in 0..hc {
                    s += f32::from(res[(r * hc + m) * h + c]);
                }
                want[c] = s / (hc as f32);
            }
            assert_bf16_close(
                &got_tap[(r * taps + 1) * h..(r * taps + 2) * h],
                &want,
                1e-2,
                1e-2,
                &format!("mhc_stream_mean_pack uint4 H=5120 r={r}"),
            );
        }
    }

    // 3. Deliverable B CUDA-graph capture safety + exact parity for ALL Phase-2 flag combos
    //    (`wide_down_tile`, `union_top5`, `wide+u5`) across `rows in {1, 4, 6, 8, 12, 24}` (H=512 -> OBI=4!)
    //    AND multi-run fused-K32 TMA prefill MoE (`rows = 96`, > PREFILL_RX=48, shared + pad!).
    {
        let h = 512usize; // H % 512 == 0 -> `wide_down_tile=true` activates OBI=4!
        let inter = 256usize;
        let e = 8usize;
        let topk = 6usize;
        let total_e = e + 1; // slot `e` is shared expert
        let k_gu = vec![2i32, 3, 4, 5, 3, 4, 2, 4, 5];
        let k_d = vec![3i32, 4, 2, 5, 4, 3, 4, 2, 5];
        let mut w13_bytes = Vec::<u8>::new();
        let mut w2_bytes = Vec::<u8>::new();
        let mut off1 = Vec::with_capacity(total_e);
        let mut off3 = Vec::with_capacity(total_e);
        let mut off2 = Vec::with_capacity(total_e);
        let mut w1_i16 = Vec::with_capacity(total_e);
        let mut w3_i16 = Vec::with_capacity(total_e);
        let mut w2_i16 = Vec::with_capacity(total_e);

        let push_aligned = |buf: &mut Vec<u8>, data: &[i16]| -> i64 {
            while buf.len() % 256 != 0 {
                buf.push(0);
            }
            let off = buf.len() as i64;
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            off
        };
        for p in 0..total_e {
            let t1 = rng.trellis_vec(h, inter, k_gu[p] as usize);
            let t3 = rng.trellis_vec(h, inter, k_gu[p] as usize);
            let t2 = rng.trellis_vec(inter, h, k_d[p] as usize);
            off1.push(push_aligned(&mut w13_bytes, &t1));
            off3.push(push_aligned(&mut w13_bytes, &t3));
            off2.push(push_aligned(&mut w2_bytes, &t2));
            w1_i16.push(t1);
            w3_i16.push(t3);
            w2_i16.push(t2);
        }
        let gu_suh = rng.f16_vec(total_e * 2 * h, 1.0);
        let gu_svh = rng.f16_vec(total_e * 2 * inter, 1.0);
        let d_suh = rng.f16_vec(total_e * inter, 1.0);
        let d_svh = rng.f16_vec(total_e * h, 1.0);
        let perm: Vec<i64> = (0..e as i64).rev().collect();

        let d_w13 = DeviceBuffer::from_slice(&w13_bytes).unwrap();
        let d_w2 = DeviceBuffer::from_slice(&w2_bytes).unwrap();
        let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
        let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
        let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
        let d_kgu = DeviceBuffer::from_slice(&k_gu).unwrap();
        let d_kd = DeviceBuffer::from_slice(&k_d).unwrap();
        let d_gu_su = DeviceBuffer::from_slice(&gu_suh).unwrap();
        let d_gu_sv = DeviceBuffer::from_slice(&gu_svh).unwrap();
        let d_d_su = DeviceBuffer::from_slice(&d_suh).unwrap();
        let d_d_sv = DeviceBuffer::from_slice(&d_svh).unwrap();
        let d_perm = DeviceBuffer::from_slice(&perm).unwrap();

        let bank = MoeBankView {
            w13_trellis: d_w13.as_ptr(),
            w2_trellis: d_w2.as_ptr(),
            off1: d_off1.as_ptr(),
            off3: d_off3.as_ptr(),
            off2: d_off2.as_ptr(),
            k_gu: d_kgu.as_ptr(),
            k_d: d_kd.as_ptr(),
            gu_suh: d_gu_su.as_ptr(),
            gu_svh: d_gu_sv.as_ptr(),
            d_suh: d_d_su.as_ptr(),
            d_svh: d_d_sv.as_ptr(),
            perm: d_perm.as_ptr(),
            num_experts: e,
            hidden: h,
            inter_local: inter,
            has_shared_slot: true,
        };
        let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);

        // Zero-dry-run CUDA-graph capture + 3x replay BEFORE eager for ALL 4 flag combinations across decode rows.
        for &rows in &[1usize, 4, 6, 8, 12, 24] {
            let x = rng.bf16_vec(rows * h, 0.25);
            let mut ids = Vec::with_capacity(rows * topk);
            let mut wts = Vec::with_capacity(rows * topk);
            for r in 0..rows {
                for j in 0..topk {
                    ids.push(((r + j) % e) as i32);
                    wts.push(0.25 + 0.05 * (j as f32));
                }
            }
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
            let d_wts = DeviceBuffer::from_slice(&wts).unwrap();

            for &(wide, u5) in &[(false, false), (true, false), (false, true), (true, true)] {
                let d_graph = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
                let d_eager = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();

                stream.begin_capture().unwrap();
                kernels
                    .moe_prep_and_grouped_pipe_full(
                        stream,
                        d_x.as_ptr(),
                        d_ids.as_ptr(),
                        d_wts.as_ptr(),
                        d_perm.as_ptr(),
                        DevicePtr::NULL,
                        &bank,
                                                d_graph.as_ptr(),
                        rows,
                        topk,
                        10.0,
                        wide,
                        u5,
                        k_mask,
                        k_mask,
                    )
                    .unwrap();
                let g = stream.end_capture_instantiate().unwrap();
                for _ in 0..3 {
                    g.launch(stream).unwrap();
                }
                stream.sync().unwrap();
                g.destroy().unwrap();

                kernels
                    .moe_prep_and_grouped_pipe_full(
                        stream,
                        d_x.as_ptr(),
                        d_ids.as_ptr(),
                        d_wts.as_ptr(),
                        d_perm.as_ptr(),
                        DevicePtr::NULL,
                        &bank,
                                                d_eager.as_ptr(),
                        rows,
                        topk,
                        10.0,
                        wide,
                        u5,
                        k_mask,
                        k_mask,
                    )
                    .unwrap();
                stream.sync().unwrap();

                let eager_h: Vec<bf16> = d_eager.copy_to_vec(rows * h).unwrap();
                let graph_h: Vec<bf16> = d_graph.copy_to_vec(rows * h).unwrap();
                assert_eq!(
                    graph_h, eager_h,
                    "CUDA-graph replay must match eager bit-for-bit (rows={rows}, wide={wide}, u5={u5})"
                );
            }
            // Also verify `wide_down_tile=true` (OBI=4) matches lossless `wide_down_tile=false` (OBI=2) bit-for-bit!
            let d_tight = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
            let d_wide = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
            kernels
                .moe_prep_and_grouped_pipe_full(
                    stream, d_x.as_ptr(), d_ids.as_ptr(), d_wts.as_ptr(), d_perm.as_ptr(), DevicePtr::NULL,
                    &bank, d_tight.as_ptr(), rows, topk, 10.0, false, false, k_mask, k_mask,
                )
                .unwrap();
            kernels
                .moe_prep_and_grouped_pipe_full(
                    stream, d_x.as_ptr(), d_ids.as_ptr(), d_wts.as_ptr(), d_perm.as_ptr(), DevicePtr::NULL,
                    &bank, d_wide.as_ptr(), rows, topk, 10.0, true, false, k_mask, k_mask,
                )
                .unwrap();
            stream.sync().unwrap();
            let tight_h: Vec<bf16> = d_tight.copy_to_vec(rows * h).unwrap();
            let wide_h: Vec<bf16> = d_wide.copy_to_vec(rows * h).unwrap();
            assert_eq!(
                wide_h, tight_h,
                "wide_down_tile (OBI=4) must match default (OBI=2) bit-for-bit at rows={rows}"
            );
        }

        // Prefill MoE (`rows = 96` -> `rows * 7 = 672 > 256`, multi-run > PREFILL_RX=48, shared + pad)
        // exercises fused `K=32` TMA + XOR-swizzled `ldmatrix_x4_a` + L2-tiled shared `w2` + 2D `finalize_bf16`!
        let p_rows = 96usize;
        let px = rng.bf16_vec(p_rows * h, 0.2);
        let mut pids = Vec::with_capacity(p_rows * topk);
        let mut pwts = Vec::with_capacity(p_rows * topk);
        let mut ppad = vec![0u8; p_rows];
        ppad[5] = 1;
        ppad[63] = 1;
        for r in 0..p_rows {
            for j in 0..topk {
                let id = if j < 2 { j } else { (r + j) % e };
                pids.push(id as i32);
                pwts.push(0.2 + 0.04 * (j as f32));
            }
        }
        let d_px = DeviceBuffer::from_slice(&px).unwrap();
        let d_pids = DeviceBuffer::from_slice(&pids).unwrap();
        let d_pwts = DeviceBuffer::from_slice(&pwts).unwrap();
        let d_ppad = DeviceBuffer::from_slice(&ppad).unwrap();
        let d_pout = DeviceBuffer::alloc_zeroed(p_rows * h * 2).unwrap();

        stream.begin_capture().unwrap();
        kernels
            .moe_prep_and_grouped_pipe_full(
                stream,
                d_px.as_ptr(),
                d_pids.as_ptr(),
                d_pwts.as_ptr(),
                d_perm.as_ptr(),
                d_ppad.as_ptr(),
                &bank,
                                d_pout.as_ptr(),
                p_rows,
                topk,
                10.0,
                false,
                false,
                k_mask,
                k_mask,
            )
            .unwrap();
        let pg = stream.end_capture_instantiate().unwrap();
        pg.launch(stream).unwrap();
        stream.sync().unwrap();
        pg.destroy().unwrap();

        let got_p: Vec<bf16> = d_pout.copy_to_vec(p_rows * h).unwrap();
        for &r in &[5usize, 63] {
            assert!(
                got_p[r * h..(r + 1) * h].iter().all(|&v| v == bf16::ZERO),
                "prefill padded row {r} must be zero"
            );
        }
        let mut w1_deq = Vec::with_capacity(total_e);
        let mut w3_deq = Vec::with_capacity(total_e);
        let mut w2_deq = Vec::with_capacity(total_e);
        for p in 0..total_e {
            w1_deq.push(exl3_decode_mul1(&w1_i16[p], h, inter, k_gu[p] as usize));
            w3_deq.push(exl3_decode_mul1(&w3_i16[p], h, inter, k_gu[p] as usize));
            w2_deq.push(exl3_decode_mul1(&w2_i16[p], inter, h, k_d[p] as usize));
        }
        for &r in &[0usize, 17, 48, 95] {
            let mut acc = vec![0.0f32; h];
            let xr = &px[r * h..(r + 1) * h];
            for j in 0..=topk {
                let (p, wgt) = if j == topk {
                    (e, 1.0f32)
                } else {
                    (perm[pids[r * topk + j] as usize] as usize, pwts[r * topk + j])
                };
                let mut xg = vec![0.0f32; h];
                let mut xu = vec![0.0f32; h];
                for c in 0..h {
                    let xv = f32::from(xr[c]);
                    xg[c] = xv * f32::from(gu_suh[(p * 2) * h + c]);
                    xu[c] = xv * f32::from(gu_suh[(p * 2 + 1) * h + c]);
                }
                had128_blocks_inplace(&mut xg);
                had128_blocks_inplace(&mut xu);
                for c in 0..h {
                    xg[c] = f16::from_f32(xg[c]).to_f32();
                    xu[c] = f16::from_f32(xu[c]).to_f32();
                }
                let mut g = vec![0.0f32; inter];
                let mut u = vec![0.0f32; inter];
                for n in 0..inter {
                    let mut sg = 0.0f32;
                    let mut su = 0.0f32;
                    for c in 0..h {
                        sg += xg[c] * w1_deq[p][c * inter + n].to_f32();
                        su += xu[c] * w3_deq[p][c * inter + n].to_f32();
                    }
                    g[n] = sg;
                    u[n] = su;
                }
                had128_blocks_inplace(&mut g);
                had128_blocks_inplace(&mut u);
                let mut a = vec![0.0f32; inter];
                for n in 0..inter {
                    let gv = (g[n] * f32::from(gu_svh[(p * 2) * inter + n])).clamp(-10.0, 10.0);
                    let uv = (u[n] * f32::from(gu_svh[(p * 2 + 1) * inter + n])).clamp(-10.0, 10.0);
                    let silu = gv / (1.0 + (-gv).exp());
                    a[n] = (silu * uv) * f32::from(d_suh[p * inter + n]);
                }
                had128_blocks_inplace(&mut a);
                for n in 0..inter {
                    a[n] = f16::from_f32(a[n]).to_f32();
                }
                let mut y = vec![0.0f32; h];
                for c in 0..h {
                    let mut sy = 0.0f32;
                    for n in 0..inter {
                        sy += a[n] * w2_deq[p][n * h + c].to_f32();
                    }
                    y[c] = sy;
                }
                had128_blocks_inplace(&mut y);
                for c in 0..h {
                    acc[c] += y[c] * f32::from(d_svh[p * h + c]) * wgt;
                }
            }
            assert_bf16_close(
                &got_p[r * h..(r + 1) * h],
                &acc,
                0.25,
                0.04,
                &format!("prefill fused-K32 TMA MoE r={r}"),
            );
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_wave3_moe_prefill_tc_rx64_parity_and_svh_safety() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_wave3_moe_prefill_tc_rx64_parity_and_svh_safety (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let hidden = 512usize;
    let inter = 256usize;
    let num_experts = 16usize;
    let total_slots = num_experts + 1; // slot 16 = shared expert
    let kernels = CudaExl3Kernels::new(0, hidden, inter).expect("CudaExl3Kernels::new");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x57A3_7C64_CAFE_9001);

    let mut w13_bank = Vec::<i16>::new();
    let mut w2_bank = Vec::<i16>::new();
    let mut off1 = Vec::with_capacity(total_slots);
    let mut off3 = Vec::with_capacity(total_slots);
    let mut off2 = Vec::with_capacity(total_slots);
    let mut k_gu_arr = Vec::with_capacity(total_slots);
    let mut k_d_arr = Vec::with_capacity(total_slots);
    let mut gu_suh = Vec::with_capacity(total_slots * 2 * hidden);
    let mut gu_svh = Vec::with_capacity(total_slots * 2 * inter);
    let mut d_suh = Vec::with_capacity(total_slots * inter);
    let mut d_svh = Vec::with_capacity(total_slots * hidden);

    // Explicitly populate real per-column non-unit float `svh` scales (matching ExLlamaV3
    // `refit_scales` range ~0.925..1.072 plus wider 0.72..1.31 perturbations) — NEVER `|svh| == 1`!
    fn refit_svh_vec(rng: &mut Rng, len: usize) -> Vec<f16> {
        (0..len)
            .map(|i| {
                let sign = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let mag = if (i % 7) == 0 {
                    rng.next_f32(0.72, 1.31)
                } else {
                    rng.next_f32(0.925, 1.072)
                };
                f16::from_f32(sign * mag)
            })
            .collect()
    }

    for p in 0..total_slots {
        let kgu = if p == num_experts { 5 } else { 2 + (p / 4) };
        let kd = if p == num_experts { 5 } else { 2 + ((p + 2) / 4).min(3) };
        let w1 = rng.trellis_vec(hidden, inter, kgu);
        let w3 = rng.trellis_vec(hidden, inter, kgu);
        let w2 = rng.trellis_vec(inter, hidden, kd);

        let pad1 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad1, 0);
        off1.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w1);

        let pad3 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad3, 0);
        off3.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w3);

        let pad2 = (128 - (w2_bank.len() % 128)) % 128;
        w2_bank.resize(w2_bank.len() + pad2, 0);
        off2.push((w2_bank.len() * 2) as i64);
        w2_bank.extend_from_slice(&w2);

        k_gu_arr.push(kgu as i32);
        k_d_arr.push(kd as i32);
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_svh.extend_from_slice(&refit_svh_vec(&mut rng, inter));
        gu_svh.extend_from_slice(&refit_svh_vec(&mut rng, inter));
        d_suh.extend_from_slice(&rng.f16_vec(inter, 0.5));
        d_svh.extend_from_slice(&refit_svh_vec(&mut rng, hidden));
    }

    let perm: Vec<i64> = (0..num_experts as i64).rev().collect();
    let d_w13 = DeviceBuffer::from_slice(&w13_bank).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_bank).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh).unwrap();
    let d_perm = DeviceBuffer::from_slice(&perm).unwrap();

    let bank = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gu_suh.as_ptr(),
        gu_svh: d_gu_svh.as_ptr(),
        d_suh: d_d_suh.as_ptr(),
        d_svh: d_d_svh.as_ptr(),
        perm: d_perm.as_ptr(),
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: true,
    };

    let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);
    let topk = 6usize;
    let limit = 10.0f32;

    let run_prefill = |d_x: &DeviceBuffer,
                       d_ids: &DeviceBuffer,
                       d_w: &DeviceBuffer,
                       pad_ptr: DevicePtr,
                       rows: usize,
                       mode: MoePrefillMode|
     -> Vec<bf16> {
        let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();
        kernels
            .moe_prep_and_grouped_pipe_with_prefill_mode(
                stream,
                d_x.as_ptr(),
                d_ids.as_ptr(),
                d_w.as_ptr(),
                DevicePtr::NULL,
                pad_ptr,
                &bank,
                                d_out.as_ptr(),
                rows,
                topk,
                limit,
                false,
                false,
                k_mask,
                k_mask,
                mode,
            )
            .unwrap();
        stream.sync().unwrap();
        d_out.copy_to_vec(rows * hidden).unwrap()
    };

    // 1. Parity across all 4 MMA row-tile regimes (`nr` in 1..16, 17..32, 33..48, 49..64, >64 multi-run),
    //    single-pass `rows=2048`, medium batch `rows=2688`, and multi-chunk `rows=8192`!
    for rows in [96usize, 200, 2048, 2688, 8192] {
        let x = rng.bf16_vec(rows * hidden, 0.25);
        let mut ids = Vec::with_capacity(rows * topk);
        let mut weights = Vec::with_capacity(rows * topk);
        let mut pad = vec![0u8; rows];
        pad[3] = 1;
        pad[rows - 1] = 1;

        for r in 0..rows {
            for j in 0..topk {
                // Skewed routing so hot experts hit >64 multi-run tiles (e.g. 135+ rows)
                // while cold experts hit 1..16, 17..32, 33..48, and 49..64 buckets!
                let id = match j {
                    0 => 0,
                    1 => 1 + (r % 2),
                    2 => 3 + (r % 3),
                    _ => (6 + (r + j * 3) % (num_experts - 6)) % num_experts,
                };
                ids.push(id as i32);
                weights.push(0.14 + 0.03 * (j as f32));
            }
        }
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
        let d_w = DeviceBuffer::from_slice(&weights).unwrap();
        let d_pad = DeviceBuffer::from_slice(&pad).unwrap();

        let got_leg = run_prefill(&d_x, &d_ids, &d_w, d_pad.as_ptr(), rows, MoePrefillMode::Legacy);
        let got_tc = run_prefill(&d_x, &d_ids, &d_w, d_pad.as_ptr(), rows, MoePrefillMode::Tc);
        let leg_f32: Vec<f32> = got_leg.iter().map(|v| v.to_f32()).collect();
        assert_bf16_close(
            &got_tc,
            &leg_f32,
            0.03,
            0.015,
            &format!("moe_prefill_tc vs legacy rows={rows}"),
        );

        // Padded rows must be exact zero.
        for &pr in &[3usize, rows - 1] {
            let slice = &got_tc[pr * hidden..(pr + 1) * hidden];
            assert!(
                slice.iter().all(|&v| v == bf16::ZERO),
                "moe_prefill_tc padded row {pr} (rows={rows}) not zero"
            );
        }
    }

    // 2. All-padded prefill edge case (`n_runs == 0`) must zero output cleanly without hanging.
    {
        let rows = 80usize;
        let x = rng.bf16_vec(rows * hidden, 0.25);
        let ids: Vec<i32> = (0..rows * topk).map(|i| (i % num_experts) as i32).collect();
        let weights = vec![0.2f32; rows * topk];
        let all_pad = vec![1u8; rows];
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
        let d_w = DeviceBuffer::from_slice(&weights).unwrap();
        let d_pad = DeviceBuffer::from_slice(&all_pad).unwrap();
        let got_tc = run_prefill(&d_x, &d_ids, &d_w, d_pad.as_ptr(), rows, MoePrefillMode::Tc);
        assert!(
            got_tc.iter().all(|&v| v == bf16::ZERO),
            "moe_prefill_tc all-padded must output exact zero"
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_wave3_mhc_prefill_fused_post_collapse_norm_and_mixes_bit_exact() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_wave3_mhc_prefill_fused_post_collapse_norm_and_mixes_bit_exact (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let max_h = 5120usize;
    let hc = 4usize;
    let kernels = CudaExl3Kernels::new(0, max_h, 1152).expect("CudaExl3Kernels::new");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x57A3_03BC_1234_5678);

    let rms_eps = 1e-20f32;
    let hc_eps = 1e-6f32;
    let hc_post_alpha = 2.0f32;
    let sinkhorn_iters = 20usize;

    // Exercise decode fallback (`rows=12`), `M_TILE=16` full (`48`) + odd partial tail (`71`),
    // `M_TILE=22` full+tail (`530`), and real V4 `H=5120` 1-wave (`rows=2048`)!
    let cases: &[(usize, usize, bool)] = &[
        (12, 512, true),
        (48, 512, true),
        (71, 512, true),
        (530, 512, false),
        (2048, 5120, false),
    ];

    for &(rows, h, check_cpu_ref) in cases {
        let d = hc * h;
        let mix_size = hc * (hc + 2);
        let x = rng.bf16_vec(rows * h, 0.5);
        let res = rng.bf16_vec(rows * d, 0.5);
        let norm_w = rng.bf16_vec(h, 1.0);
        let comb: Vec<f32> = (0..rows * hc * hc).map(|_| rng.next_f32(0.05, 0.45)).collect();
        let post: Vec<f32> = (0..rows * hc).map(|_| rng.next_f32(0.1, 1.9)).collect();
        let pre: Vec<f32> = (0..rows * hc).map(|_| rng.next_f32(0.1, 0.9)).collect();
        let hc_fn: Vec<f32> = (0..mix_size * d).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let hc_scale = [0.25f32, 0.35, 0.15];
        let hc_base: Vec<f32> = (0..mix_size).map(|_| rng.next_f32(-0.5, 0.5)).collect();

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
        let d_comb = DeviceBuffer::from_slice(&comb).unwrap();
        let d_post = DeviceBuffer::from_slice(&post).unwrap();
        let d_pre = DeviceBuffer::from_slice(&pre).unwrap();
        let d_fn = DeviceBuffer::from_slice(&hc_fn).unwrap();
        let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
        let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

        // Reference: separate `mhc_post_collapse_norm` + `mhc_compute_mixes` on GPU.
        let d_rout_ref = DeviceBuffer::alloc_zeroed(rows * d * 2).unwrap();
        let d_li_ref = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
        let d_pre_ref = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_ref = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_ref = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        kernels
            .mhc_post_collapse_norm(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                d_rout_ref.as_ptr(),
                d_li_ref.as_ptr(),
                rows,
                h,
                rms_eps,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes(
                stream,
                d_rout_ref.as_ptr(),
                d_fn.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_ref.as_ptr(),
                d_post_ref.as_ptr(),
                d_comb_ref.as_ptr(),
                rows,
                h,
                hc,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters,
            )
            .unwrap();

        // Candidate: single-kernel fused `mhc_post_collapse_norm_and_mixes`.
        let d_rout_fus = DeviceBuffer::alloc_zeroed(rows * d * 2).unwrap();
        let d_li_fus = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
        let d_pre_fus = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_fus = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_fus = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        kernels
            .mhc_post_collapse_norm_and_mixes(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                d_rout_fus.as_ptr(),
                d_li_fus.as_ptr(),
                d_fn.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_fus.as_ptr(),
                d_post_fus.as_ptr(),
                d_comb_fus.as_ptr(),
                rows,
                h,
                hc,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters,
            )
            .unwrap();
        stream.sync().unwrap();

        let rout_ref: Vec<bf16> = d_rout_ref.copy_to_vec(rows * d).unwrap();
        let rout_fus: Vec<bf16> = d_rout_fus.copy_to_vec(rows * d).unwrap();
        assert_eq!(
            rout_fus, rout_ref,
            "fused mHC residual_out must be bit-for-bit identical (rows={rows}, h={h})"
        );

        let li_ref: Vec<bf16> = d_li_ref.copy_to_vec(rows * h).unwrap();
        let li_fus: Vec<bf16> = d_li_fus.copy_to_vec(rows * h).unwrap();
        let max_bf16_ulp = |xs: &[bf16], ys: &[bf16]| -> u32 {
            xs.iter()
                .zip(ys.iter())
                .map(|(&a, &b)| {
                    if a.to_f32() == 0.0 && b.to_f32() == 0.0 {
                        0u32
                    } else {
                        u32::from(a.to_bits().abs_diff(b.to_bits()))
                    }
                })
                .max()
                .unwrap_or(0)
        };
        let max_li_ulp = max_bf16_ulp(&li_fus, &li_ref);
        assert!(
            max_li_ulp <= 1,
            "fused mHC layer_input max BF16 ULP {max_li_ulp} > 1 (rows={rows}, h={h})"
        );

        let pre_ref: Vec<f32> = d_pre_ref.copy_to_vec(rows * hc).unwrap();
        let post_ref: Vec<f32> = d_post_ref.copy_to_vec(rows * hc).unwrap();
        let comb_ref: Vec<f32> = d_comb_ref.copy_to_vec(rows * hc * hc).unwrap();
        let pre_fus: Vec<f32> = d_pre_fus.copy_to_vec(rows * hc).unwrap();
        let post_fus: Vec<f32> = d_post_fus.copy_to_vec(rows * hc).unwrap();
        let comb_fus: Vec<f32> = d_comb_fus.copy_to_vec(rows * hc * hc).unwrap();
        for (name, got, want) in [
            ("pre", &pre_fus, &pre_ref),
            ("post", &post_fus, &post_ref),
            ("comb", &comb_fus, &comb_ref),
        ] {
            let max_e = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_e < 1e-5,
                "fused mHC {name} max abs diff {max_e} >= 1e-5 vs separate GPU (rows={rows}, h={h})"
            );
        }

        if check_cpu_ref {
            let (cpu_rout, cpu_li) =
                mhc_post_collapse_norm_ref(&x, &res, &comb, &post, &pre, &norm_w, rows, h, rms_eps);
            let rout_cpu_ulp = max_bf16_ulp(&rout_fus, &cpu_rout);
            assert!(
                rout_cpu_ulp <= 1,
                "fused mHC residual_out max BF16 ULP {rout_cpu_ulp} > 1 vs CPU FP64 ref (rows={rows})"
            );
            let cpu_li_f32: Vec<f32> = cpu_li.iter().map(|v| v.to_f32()).collect();
            assert_bf16_close(&li_fus, &cpu_li_f32, 2e-2, 1e-2, &format!("fused mHC li vs CPU rows={rows}"));
            let (cpu_pre, cpu_post, cpu_comb) = mhc_compute_mixes_ref(
                &rout_fus,
                &hc_fn,
                &hc_scale,
                &hc_base,
                rows,
                h,
                hc,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters,
            );
            for (name, got, want) in [
                ("pre", &pre_fus, &cpu_pre),
                ("post", &post_fus, &cpu_post),
                ("comb", &comb_fus, &cpu_comb),
            ] {
                let max_e = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_e < 1e-5,
                    "fused mHC {name} max abs diff {max_e} >= 1e-5 vs CPU FP64 ref (rows={rows})"
                );
            }
        }

        // Also test `residual_out == DevicePtr::NULL` skip-write mode (`rows=71` skip-write path):
        // must match non-null `layer_input`, `out_pre`, `out_post`, `out_comb` bit-for-bit!
        if rows == 71 {
            let d_li_null = DeviceBuffer::alloc_zeroed(rows * h * 2).unwrap();
            let d_pre_null = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_post_null = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
            let d_comb_null = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
            kernels
                .mhc_post_collapse_norm_and_mixes(
                    stream,
                    d_x.as_ptr(),
                    d_res.as_ptr(),
                    d_comb.as_ptr(),
                    d_post.as_ptr(),
                    d_pre.as_ptr(),
                    d_nw.as_ptr(),
                    DevicePtr::NULL,
                    d_li_null.as_ptr(),
                    d_fn.as_ptr(),
                    d_sc.as_ptr(),
                    d_bs.as_ptr(),
                    d_pre_null.as_ptr(),
                    d_post_null.as_ptr(),
                    d_comb_null.as_ptr(),
                    rows,
                    h,
                    hc,
                    rms_eps,
                    hc_eps,
                    hc_post_alpha,
                    sinkhorn_iters,
                )
                .unwrap();
            stream.sync().unwrap();
            assert_eq!(d_li_null.copy_to_vec::<bf16>(rows * h).unwrap(), li_fus);
            assert_eq!(d_pre_null.copy_to_vec::<f32>(rows * hc).unwrap(), pre_fus);
            assert_eq!(d_post_null.copy_to_vec::<f32>(rows * hc).unwrap(), post_fus);
            assert_eq!(d_comb_null.copy_to_vec::<f32>(rows * hc * hc).unwrap(), comb_fus);
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_wave3_prefill_moe_and_mhc_real_dim_microbench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_wave3_prefill_moe_and_mhc_real_dim_microbench (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let hidden = 5120usize;
    let inter = 1152usize;
    let num_experts = 384usize;
    let total_slots = num_experts + 1;
    let topk = 6usize;
    let hc = 4usize;
    let bench_mode = std::env::var("DSV4_WAVE3_BENCH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let iters = if bench_mode { 10usize } else { 1usize };

    let kernels = CudaExl3Kernels::new(0, hidden, inter).expect("CudaExl3Kernels::new");
    let stream = CudaStream::create().expect("stream");
    let e0 = CudaEvent::create_with_timing().expect("e0");
    let e1 = CudaEvent::create_with_timing().expect("e1");
    let d_flush = DeviceBuffer::alloc_zeroed(48 << 20).expect("l2 flush");

    // 1. Real V4 TP2 MoE bank (H=5120, I=1152, E=384+1, K2/3/4/5 mix) — zero-initialized trellis
    //    (EXL3 mul1 decodes 0 to non-zero codebook entries, exercising full real DRAM & MMA math!).
    let mut off1 = Vec::with_capacity(total_slots);
    let mut off3 = Vec::with_capacity(total_slots);
    let mut off2 = Vec::with_capacity(total_slots);
    let mut k_gu_arr = Vec::with_capacity(total_slots);
    let mut k_d_arr = Vec::with_capacity(total_slots);
    let mut b13 = 0usize;
    let mut b2 = 0usize;
    let align256 = |x: usize| (x + 255) & !255;
    for p in 0..total_slots {
        let k = if p == num_experts {
            5usize
        } else if p < 192 {
            2
        } else if p < 288 {
            3
        } else if p < 352 {
            4
        } else {
            5
        };
        let sz13 = (hidden / 16) * (inter / 16) * 32 * k;
        let sz2 = (inter / 16) * (hidden / 16) * 32 * k;
        b13 = align256(b13);
        off1.push(b13 as i64);
        b13 += sz13;
        b13 = align256(b13);
        off3.push(b13 as i64);
        b13 += sz13;
        b2 = align256(b2);
        off2.push(b2 as i64);
        b2 += sz2;
        k_gu_arr.push(k as i32);
        k_d_arr.push(k as i32);
    }

    let d_w13 = DeviceBuffer::alloc_zeroed(b13).expect("d_w13");
    let d_w2 = DeviceBuffer::alloc_zeroed(b2).expect("d_w2");
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let one_f16 = f16::from_f32(0.97);
    let gu_suh_h = vec![one_f16; total_slots * 2 * hidden];
    let gu_svh_h = vec![f16::from_f32(1.03); total_slots * 2 * inter];
    let d_suh_h = vec![one_f16; total_slots * inter];
    let d_svh_h = vec![f16::from_f32(0.94); total_slots * hidden];
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh_h).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh_h).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh_h).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh_h).unwrap();
    let bank = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gu_suh.as_ptr(),
        gu_svh: d_gu_svh.as_ptr(),
        d_suh: d_d_suh.as_ptr(),
        d_svh: d_d_svh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: true,
    };

    let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);
    let max_m = 8192usize;
    let x_h = vec![bf16::from_f32(0.125); max_m * hidden];
    let mut ids_h = Vec::with_capacity(max_m * topk);
    for r in 0..max_m {
        for j in 0..topk {
            ids_h.push(((r * 13 + j * 47) % num_experts) as i32);
        }
    }
    let w_h = vec![0.25f32; max_m * topk];
    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_ids = DeviceBuffer::from_slice(&ids_h).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_h).unwrap();
    let d_out_leg = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();
    let d_out_tc = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();

    for &m in &[2048usize, 8192] {
        let mut leg_ms = Vec::with_capacity(iters);
        let mut tc_ms = Vec::with_capacity(iters);
        if bench_mode {
            for mode in [MoePrefillMode::Legacy, MoePrefillMode::Tc] {
                kernels
                    .moe_prep_and_grouped_pipe_with_prefill_mode(
                        stream, d_x.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(), DevicePtr::NULL, DevicePtr::NULL,
                        &bank, d_out_tc.as_ptr(), m, topk, 10.0, false, false, k_mask, k_mask, mode,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
        }
        for it in 0..iters {
            for step in 0..2 {
                let run_tc = ((it + step) & 1) == 1;
                if bench_mode {
                    d_flush.zero_async(stream).unwrap();
                }
                e0.record(stream).unwrap();
                kernels
                    .moe_prep_and_grouped_pipe_with_prefill_mode(
                        stream,
                        d_x.as_ptr(),
                        d_ids.as_ptr(),
                        d_w.as_ptr(),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        &bank,
                                                if run_tc { d_out_tc.as_ptr() } else { d_out_leg.as_ptr() },
                        m,
                        topk,
                        10.0,
                        false,
                        false,
                        k_mask,
                        k_mask,
                        if run_tc { MoePrefillMode::Tc } else { MoePrefillMode::Legacy },
                    )
                    .unwrap();
                e1.record(stream).unwrap();
                e1.sync().unwrap();
                let ms = e0.elapsed_ms(e1).unwrap();
                if run_tc {
                    tc_ms.push(ms);
                } else {
                    leg_ms.push(ms);
                }
            }
        }
        // Check parity on first 16 rows (all real V4 dimensions, real non-unit svh).
        let sample = 16 * hidden;
        let leg_s: Vec<bf16> = d_out_leg.copy_to_vec(sample).unwrap();
        let tc_s: Vec<bf16> = d_out_tc.copy_to_vec(sample).unwrap();
        let leg_f32: Vec<f32> = leg_s.iter().map(|v| v.to_f32()).collect();
        assert_bf16_close(&tc_s, &leg_f32, 0.05, 0.02, &format!("real-dim moe_prefill_tc vs legacy m={m}"));
        if bench_mode {
            leg_ms.sort_by(|a, b| a.total_cmp(b));
            tc_ms.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "[wave3-bench] MoE prefill H=5120 I=1152 E=384+1 m={m}: Legacy={:.3} ms | Tc(RX=64)={:.3} ms (delta={:+.3} ms)",
                leg_ms[iters / 2],
                tc_ms[iters / 2],
                tc_ms[iters / 2] - leg_ms[iters / 2],
            );
        }
    }

    // Drop large MoE bank before allocating 8192-row mHC residual buffers.
    drop(d_w13);
    drop(d_w2);

    // 2. Real V4 mHC prefill boundary (H=5120, hc=4, m=2048 & m=8192): separate vs fused.
    let d_dim = hc * hidden;
    let mix_size = hc * (hc + 2);
    let d_res = DeviceBuffer::alloc_zeroed(max_m * d_dim * 2).unwrap();
    let d_rout_sep = DeviceBuffer::alloc_zeroed(max_m * d_dim * 2).unwrap();
    let d_rout_fus = DeviceBuffer::alloc_zeroed(max_m * d_dim * 2).unwrap();
    let d_li_sep = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();
    let d_li_fus = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();
    let d_nw = DeviceBuffer::from_slice(&vec![bf16::from_f32(1.0); hidden]).unwrap();
    let d_comb = DeviceBuffer::from_slice(&vec![0.25f32; max_m * hc * hc]).unwrap();
    let d_post = DeviceBuffer::from_slice(&vec![0.5f32; max_m * hc]).unwrap();
    let d_pre = DeviceBuffer::from_slice(&vec![0.25f32; max_m * hc]).unwrap();
    let d_fn = DeviceBuffer::from_slice(&vec![0.01f32; mix_size * d_dim]).unwrap();
    let d_sc = DeviceBuffer::from_slice(&[0.2f32, 0.3, 0.1]).unwrap();
    let d_bs = DeviceBuffer::from_slice(&vec![0.05f32; mix_size]).unwrap();
    let d_op_s = DeviceBuffer::alloc_zeroed(max_m * hc * 4).unwrap();
    let d_oq_s = DeviceBuffer::alloc_zeroed(max_m * hc * 4).unwrap();
    let d_oc_s = DeviceBuffer::alloc_zeroed(max_m * hc * hc * 4).unwrap();
    let d_op_f = DeviceBuffer::alloc_zeroed(max_m * hc * 4).unwrap();
    let d_oq_f = DeviceBuffer::alloc_zeroed(max_m * hc * 4).unwrap();
    let d_oc_f = DeviceBuffer::alloc_zeroed(max_m * hc * hc * 4).unwrap();

    for &m in &[2048usize, 8192] {
        let mut sep_ms = Vec::with_capacity(iters);
        let mut fus_ms = Vec::with_capacity(iters);
        for it in 0..iters {
            for step in 0..2 {
                let run_fus = ((it + step) & 1) == 1;
                if bench_mode {
                    d_flush.zero_async(stream).unwrap();
                }
                e0.record(stream).unwrap();
                if run_fus {
                    kernels
                        .mhc_post_collapse_norm_and_mixes(
                            stream, d_x.as_ptr(), d_res.as_ptr(), d_comb.as_ptr(), d_post.as_ptr(), d_pre.as_ptr(),
                            d_nw.as_ptr(), d_rout_fus.as_ptr(), d_li_fus.as_ptr(), d_fn.as_ptr(), d_sc.as_ptr(),
                            d_bs.as_ptr(), d_op_f.as_ptr(), d_oq_f.as_ptr(), d_oc_f.as_ptr(), m, hidden, hc, 1e-20,
                            1e-6, 2.0, 20,
                        )
                        .unwrap();
                } else {
                    kernels
                        .mhc_post_collapse_norm(
                            stream, d_x.as_ptr(), d_res.as_ptr(), d_comb.as_ptr(), d_post.as_ptr(), d_pre.as_ptr(),
                            d_nw.as_ptr(), d_rout_sep.as_ptr(), d_li_sep.as_ptr(), m, hidden, 1e-20,
                        )
                        .unwrap();
                    kernels
                        .mhc_compute_mixes(
                            stream, d_rout_sep.as_ptr(), d_fn.as_ptr(), d_sc.as_ptr(), d_bs.as_ptr(), d_op_s.as_ptr(),
                            d_oq_s.as_ptr(), d_oc_s.as_ptr(), m, hidden, hc, 1e-20, 1e-6, 2.0, 20,
                        )
                        .unwrap();
                }
                e1.record(stream).unwrap();
                e1.sync().unwrap();
                let ms = e0.elapsed_ms(e1).unwrap();
                if run_fus {
                    fus_ms.push(ms);
                } else {
                    sep_ms.push(ms);
                }
            }
        }
        assert_eq!(
            d_rout_fus.copy_to_vec::<bf16>(16 * d_dim).unwrap(),
            d_rout_sep.copy_to_vec::<bf16>(16 * d_dim).unwrap(),
            "real-dim fused mHC residual_out bit-exact check m={m}"
        );
        if bench_mode {
            sep_ms.sort_by(|a, b| a.total_cmp(b));
            fus_ms.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "[wave3-bench] mHC prefill H=5120 hc=4 m={m}: Separate={:.3} ms | Fused={:.3} ms (delta={:+.3} ms, 77-boundary={:+.2} ms)",
                sep_ms[iters / 2],
                fus_ms[iters / 2],
                fus_ms[iters / 2] - sep_ms[iters / 2],
                (fus_ms[iters / 2] - sep_ms[iters / 2]) * 77.0,
            );
        }
    }

    e0.destroy().unwrap();
    e1.destroy().unwrap();
    stream.destroy().unwrap();
}

#[test]
fn gpu_mode0_bf16_router_bw_parity_and_cold_l2_bench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::new(0, 5120, 1024).expect("CudaExl3Kernels::new");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x7021_84F3_55AA_1234);

    // 1a. Exact V4 router shape [384, 5120] across BOTH rows <= 16 (N_TILE=8 fused) and
    //     rows > 16 (N_TILE=32 cp.async + multi-CTA PDL top-k) with `bias_vl` image-sentinel tokens.
    let n_exp = 384usize;
    let hidden = 5120usize;
    let topk = 6usize;
    let scale = 1.5f32;
    let w_router = rng.bf16_vec(n_exp * hidden, 0.25);
    let bias_router: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    let bias_vl_router: Vec<f32> = (0..n_exp).map(|_| rng.next_f32(-0.3, 0.3)).collect();
    let d_w_router = DeviceBuffer::from_slice(&w_router).unwrap();
    let d_bias = DeviceBuffer::from_slice(&bias_router).unwrap();
    let d_bias_vl = DeviceBuffer::from_slice(&bias_vl_router).unwrap();

    let max_m = 32usize;
    let x_router = rng.bf16_vec(max_m * hidden, 0.25);
    let tids_router: Vec<i64> = (0..max_m)
        .map(|r| {
            if r % 3 == 1 {
                DEFAULT_IMAGE_SENTINEL_LO + (r % 5) as i64
            } else {
                1000 + r as i64
            }
        })
        .collect();
    let d_x_router = DeviceBuffer::from_slice(&x_router).unwrap();
    let d_tids = DeviceBuffer::from_slice(&tids_router).unwrap();
    let d_ids_new = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();
    let d_wts_new = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();
    let d_ids_ref = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();
    let d_wts_ref = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();

    // Compute full 32-row CPU reference once (slices cleanly per M since rows are independent).
    let (want_all_ids, want_all_wts) = router_topk_ref(
        &x_router,
        &w_router,
        &bias_router,
        Some(&bias_vl_router),
        Some(&tids_router),
        DEFAULT_IMAGE_SENTINEL_LO,
        max_m,
        n_exp,
        hidden,
        topk,
        scale,
    );

    for &m in &[1usize, 2, 4, 6, 8, 12, 16, 17, 20, 24, 28, 32] {
        kernels
            .router_topk(
                stream,
                d_x_router.as_ptr(),
                d_w_router.as_ptr(),
                d_bias.as_ptr(),
                d_bias_vl.as_ptr(),
                d_tids.as_ptr(),
                d_ids_new.as_ptr(),
                d_wts_new.as_ptr(),
                m,
                n_exp,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();

        let got_ids: Vec<i32> = d_ids_new.copy_to_vec(m * topk).unwrap();
        let got_wts: Vec<f32> = d_wts_new.copy_to_vec(m * topk).unwrap();
        assert_eq!(got_ids, want_all_ids[..m * topk], "router_topk vs CPU ref ids mismatch at M={m}");
        for (i, (&g, &r)) in got_wts.iter().zip(want_all_wts[..m * topk].iter()).enumerate() {
            assert!(
                (g - r).abs() < 1e-4,
                "router_topk vs CPU ref w[{i}] at M={m}: {g} vs {r}"
            );
        }
    }

    // 1b. Exact lowest-index tie-breaking, NaN->-1e30 guard (both <=16 & >16 paths),
    //     non-128 tail K=160, non-32 N=40, dynamic FIXED_K=-1 topk=8 at M=20 (`nt32` path).
    {
        let w_zero = vec![bf16::ZERO; n_exp * 256];
        let x_tie = rng.bf16_vec(24 * 256, 0.5);
        let d_wz = DeviceBuffer::from_slice(&w_zero).unwrap();
        let d_xt = DeviceBuffer::from_slice(&x_tie).unwrap();

        // Identical scores -> strictly [0, 1, 2, 3, 4, 5] on every row.
        let bias_tie = vec![0.25f32; n_exp];
        let d_bt = DeviceBuffer::from_slice(&bias_tie).unwrap();
        for &m in &[1usize, 8, 24] {
            kernels
                .router_topk(
                    stream,
                    d_xt.as_ptr(),
                    d_wz.as_ptr(),
                    d_bt.as_ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_ids_new.as_ptr(),
                    d_wts_new.as_ptr(),
                    m,
                    n_exp,
                    256,
                    6,
                    1.5,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_ids: Vec<i32> = d_ids_new.copy_to_vec(m * 6).unwrap();
            for r in 0..m {
                assert_eq!(
                    &got_ids[r * 6..(r + 1) * 6],
                    &[0, 1, 2, 3, 4, 5],
                    "tie-break lowest-index failed at M={m} row={r}"
                );
            }
        }

        // Partial NaN bias: experts 0..378 are NaN, 378..384 are valid -> must pick [378..383].
        let mut bias_nan = vec![f32::NAN; n_exp];
        for b in &mut bias_nan[378..384] {
            *b = 0.5;
        }
        let d_bn = DeviceBuffer::from_slice(&bias_nan).unwrap();
        for &m in &[12usize, 24] {
            kernels
                .router_topk(
                    stream,
                    d_xt.as_ptr(),
                    d_wz.as_ptr(),
                    d_bn.as_ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_ids_new.as_ptr(),
                    d_wts_new.as_ptr(),
                    m,
                    n_exp,
                    256,
                    6,
                    1.5,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_ids: Vec<i32> = d_ids_new.copy_to_vec(m * 6).unwrap();
            for r in 0..m {
                assert_eq!(
                    &got_ids[r * 6..(r + 1) * 6],
                    &[378, 379, 380, 381, 382, 383],
                    "NaN->-1e30 guard failed at M={m} row={r}"
                );
            }
        }

        // All-NaN bias: all tie at -1e30 -> lowest-index [0, 1, 2, 3, 4, 5].
        let bias_all_nan = vec![f32::NAN; n_exp];
        let d_ban = DeviceBuffer::from_slice(&bias_all_nan).unwrap();
        for &m in &[4usize, 20] {
            kernels
                .router_topk(
                    stream,
                    d_xt.as_ptr(),
                    d_wz.as_ptr(),
                    d_ban.as_ptr(),
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    d_ids_new.as_ptr(),
                    d_wts_new.as_ptr(),
                    m,
                    n_exp,
                    256,
                    6,
                    1.5,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_all_nan: Vec<i32> = d_ids_new.copy_to_vec(m * 6).unwrap();
            for r in 0..m {
                assert_eq!(
                    &got_all_nan[r * 6..(r + 1) * 6],
                    &[0, 1, 2, 3, 4, 5],
                    "all-NaN lowest-index failed at M={m} row={r}"
                );
            }
        }

        // Non-128 tail K=160, non-32 N=40, dynamic FIXED_K=-1 topk=8 at M=20 (exercises `nt32`!).
        let m_tail = 20usize;
        let k_tail = 160usize;
        let n_tail = 40usize;
        let topk_tail = 8usize;
        let x_tail = rng.bf16_vec(m_tail * k_tail, 0.35);
        let w_tail = rng.bf16_vec(n_tail * k_tail, 0.35);
        let b_tail: Vec<f32> = (0..n_tail).map(|_| rng.next_f32(-0.4, 0.4)).collect();
        let d_xtail = DeviceBuffer::from_slice(&x_tail).unwrap();
        let d_wtail = DeviceBuffer::from_slice(&w_tail).unwrap();
        let d_btail = DeviceBuffer::from_slice(&b_tail).unwrap();
        let d_ids_t = DeviceBuffer::alloc_zeroed(m_tail * topk_tail * 4).unwrap();
        let d_wts_t = DeviceBuffer::alloc_zeroed(m_tail * topk_tail * 4).unwrap();
        kernels
            .router_topk(
                stream,
                d_xtail.as_ptr(),
                d_wtail.as_ptr(),
                d_btail.as_ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                d_ids_t.as_ptr(),
                d_wts_t.as_ptr(),
                m_tail,
                n_tail,
                k_tail,
                topk_tail,
                1.5,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_t_ids: Vec<i32> = d_ids_t.copy_to_vec(m_tail * topk_tail).unwrap();
        let got_t_wts: Vec<f32> = d_wts_t.copy_to_vec(m_tail * topk_tail).unwrap();
        let (want_t_ids, want_t_wts) = router_topk_ref(
            &x_tail,
            &w_tail,
            &b_tail,
            None,
            None,
            DEFAULT_IMAGE_SENTINEL_LO,
            m_tail,
            n_tail,
            k_tail,
            topk_tail,
            1.5,
        );
        assert_eq!(got_t_ids, want_t_ids, "router_topk K=160 N=40 topk=8 M=20 ids mismatch");
        for (i, (&g, &r)) in got_t_wts.iter().zip(want_t_wts.iter()).enumerate() {
            assert!((g - r).abs() < 1e-4, "router_topk K=160 N=40 topk=8 M=20 w[{i}]: {g} vs {r}");
        }
    }

    // 1c. CUDA Graph capture + 2x replay at M=6 (`<=16` fused) and M=24 (`>16` nt32 + PDL top-k).
    for &m in &[6usize, 24] {
        kernels
            .router_topk(
                stream,
                d_x_router.as_ptr(),
                d_w_router.as_ptr(),
                d_bias.as_ptr(),
                d_bias_vl.as_ptr(),
                d_tids.as_ptr(),
                d_ids_ref.as_ptr(),
                d_wts_ref.as_ptr(),
                m,
                n_exp,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();
        let eager_ids: Vec<i32> = d_ids_ref.copy_to_vec(m * topk).unwrap();
        let eager_wts: Vec<f32> = d_wts_ref.copy_to_vec(m * topk).unwrap();

        stream.begin_capture().unwrap();
        kernels
            .router_topk(
                stream,
                d_x_router.as_ptr(),
                d_w_router.as_ptr(),
                d_bias.as_ptr(),
                d_bias_vl.as_ptr(),
                d_tids.as_ptr(),
                d_ids_new.as_ptr(),
                d_wts_new.as_ptr(),
                m,
                n_exp,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        let exec = stream.end_capture_instantiate().unwrap();
        for rep in 0..2 {
            d_ids_new.zero_async(stream).unwrap();
            d_wts_new.zero_async(stream).unwrap();
            exec.launch(stream).unwrap();
            stream.sync().unwrap();
            let g_ids: Vec<i32> = d_ids_new.copy_to_vec(m * topk).unwrap();
            let g_wts: Vec<f32> = d_wts_new.copy_to_vec(m * topk).unwrap();
            assert_eq!(g_ids, eager_ids, "router_topk CUDA graph M={m} rep={rep} ids mismatch");
            assert_eq!(g_wts, eager_wts, "router_topk CUDA graph M={m} rep={rep} wts mismatch");
        }
        exec.destroy().unwrap();
    }

    // 1d. `bf16_row_gemv` parity covering BOTH <=16 (`N_TILE=8`) and >16 (`N_TILE=32` MODE=0 & MODE=1)
    //     on compressor [512, 5120] (BF16 & FP32), idx.wk [128, 512], MODE=0 (K=128) & tail N=140, K=160.
    let n_comp = 512usize;
    let w_comp = rng.bf16_vec(n_comp * hidden, 0.25);
    let d_w_comp = DeviceBuffer::from_slice(&w_comp).unwrap();
    let d_out_bf16 = DeviceBuffer::alloc_zeroed(max_m * n_comp * 2).unwrap();
    let d_out_f32 = DeviceBuffer::alloc_zeroed(max_m * n_comp * 4).unwrap();

    // Compute exact CPU reference for sampled rows [0, 5, 15, 19, 23, 30] of compressor [512, 5120].
    let sample_rows = [0usize, 5, 15, 19, 23, 30];
    let mut comp_ref_rows: Vec<Vec<f32>> = Vec::with_capacity(sample_rows.len());
    for &r in &sample_rows {
        let mut row_ref = vec![0.0f32; n_comp];
        for c in 0..n_comp {
            let mut acc = 0.0f32;
            for j in 0..hidden {
                acc += x_router[r * hidden + j].to_f32() * w_comp[c * hidden + j].to_f32();
            }
            row_ref[c] = acc;
        }
        comp_ref_rows.push(row_ref);
    }

    for &m in &[1usize, 6, 16, 20, 24, 31] {
        kernels
            .bf16_row_gemv(
                stream,
                d_x_router.as_ptr(),
                d_w_comp.as_ptr(),
                d_out_bf16.as_ptr(),
                m,
                hidden,
                n_comp,
                false,
            )
            .unwrap();
        kernels
            .bf16_row_gemv(
                stream,
                d_x_router.as_ptr(),
                d_w_comp.as_ptr(),
                d_out_f32.as_ptr(),
                m,
                hidden,
                n_comp,
                true,
            )
            .unwrap();
        stream.sync().unwrap();

        let got_bf: Vec<bf16> = d_out_bf16.copy_to_vec(m * n_comp).unwrap();
        let got_f32: Vec<f32> = d_out_f32.copy_to_vec(m * n_comp).unwrap();
        for (si, &r) in sample_rows.iter().enumerate() {
            if r >= m {
                continue;
            }
            let want = &comp_ref_rows[si];
            assert_bf16_close(
                &got_bf[r * n_comp..(r + 1) * n_comp],
                want,
                5e-2,
                2e-2,
                &format!("bf16_row_gemv [512,5120] bf16 M={m} r={r}"),
            );
            for (c, (&g, &w)) in got_f32[r * n_comp..(r + 1) * n_comp].iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 5e-3 + 1e-3 * w.abs(),
                    "bf16_row_gemv [512,5120] f32 M={m} [{r},{c}]: {g} vs {w}"
                );
            }
        }
    }

    // MODE=0 (`k_splits=1`, K=128 at M=20 & M=28) and MODE=1 tail non-32 N=140, K=160 & idx.wk [128, 512] vs CPU ref.
    for &(m_g, k_g, n_g) in &[
        (20usize, 128usize, 140usize),
        (28usize, 128usize, 140usize),
        (20usize, 160usize, 140usize),
        (24usize, 512usize, 128usize),
    ] {
        let xg = rng.bf16_vec(m_g * k_g, 0.35);
        let wg = rng.bf16_vec(n_g * k_g, 0.35);
        let d_xg = DeviceBuffer::from_slice(&xg).unwrap();
        let d_wg = DeviceBuffer::from_slice(&wg).unwrap();
        let d_og = DeviceBuffer::alloc_zeroed(m_g * n_g * 4).unwrap();
        let d_ob = DeviceBuffer::alloc_zeroed(m_g * n_g * 2).unwrap();
        kernels
            .bf16_row_gemv(stream, d_xg.as_ptr(), d_wg.as_ptr(), d_og.as_ptr(), m_g, k_g, n_g, true)
            .unwrap();
        kernels
            .bf16_row_gemv(stream, d_xg.as_ptr(), d_wg.as_ptr(), d_ob.as_ptr(), m_g, k_g, n_g, false)
            .unwrap();
        stream.sync().unwrap();
        let got_g: Vec<f32> = d_og.copy_to_vec(m_g * n_g).unwrap();
        let got_b: Vec<bf16> = d_ob.copy_to_vec(m_g * n_g).unwrap();
        let mut want_all = vec![0.0f32; m_g * n_g];
        for r in 0..m_g {
            for c in 0..n_g {
                let mut acc = 0.0f32;
                for j in 0..k_g {
                    acc += xg[r * k_g + j].to_f32() * wg[c * k_g + j].to_f32();
                }
                want_all[r * n_g + c] = acc;
                let g = got_g[r * n_g + c];
                assert!(
                    (g - acc).abs() <= 5e-3 + 1e-3 * acc.abs(),
                    "bf16_row_gemv f32 M={m_g} K={k_g} N={n_g} [{r},{c}]: {g} vs {acc}"
                );
            }
        }
        assert_bf16_close(
            &got_b,
            &want_all,
            5e-2,
            2e-2,
            &format!("bf16_row_gemv bf16 M={m_g} K={k_g} N={n_g}"),
        );
    }

    // 2. Cold-L2 (48 MiB flush) timing sweep (`DSV4_ROUTER_BENCH=1` -> 15 iters; default 1 iter).
    let bench_mode = std::env::var("DSV4_ROUTER_BENCH").ok().as_deref() == Some("1");
    let iters = if bench_mode { 15usize } else { 1usize };
    let d_flush = DeviceBuffer::alloc_zeroed(48 * 1024 * 1024).unwrap();
    let e0 = CudaEvent::create_with_timing().unwrap();
    let e1 = CudaEvent::create_with_timing().unwrap();

    if bench_mode {
        eprintln!("=== Cold-L2 (48 MiB flush) Router [384, 5120] x 40L (157.29 MB/step) ===");
        eprintln!("{:>4} | {:>10} {:>8} {:>9}", "M", "us/L", "GB/s", "40L ms");
    }
    let router_bytes = (n_exp * hidden * 2) as f64;
    for &m in &[1usize, 2, 4, 6, 8, 12, 16, 24, 32] {
        kernels
            .router_topk(
                stream,
                d_x_router.as_ptr(),
                d_w_router.as_ptr(),
                d_bias.as_ptr(),
                d_bias_vl.as_ptr(),
                d_tids.as_ptr(),
                d_ids_new.as_ptr(),
                d_wts_new.as_ptr(),
                m,
                n_exp,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();

        let mut ms_v = Vec::with_capacity(iters);
        for _ in 0..iters {
            if bench_mode {
                d_flush.zero_async(stream).unwrap();
            }
            e0.record(stream).unwrap();
            kernels
                .router_topk(
                    stream,
                    d_x_router.as_ptr(),
                    d_w_router.as_ptr(),
                    d_bias.as_ptr(),
                    d_bias_vl.as_ptr(),
                    d_tids.as_ptr(),
                    d_ids_new.as_ptr(),
                    d_wts_new.as_ptr(),
                    m,
                    n_exp,
                    hidden,
                    topk,
                    scale,
                )
                .unwrap();
            e1.record(stream).unwrap();
            e1.sync().unwrap();
            ms_v.push(e0.elapsed_ms(e1).unwrap());
        }
        if bench_mode {
            ms_v.sort_by(|a, b| a.total_cmp(b));
            let us = ms_v[iters / 2] as f64 * 1000.0;
            let gb = (router_bytes / 1e9) / (us / 1e6);
            eprintln!("{:>4} | {:>10.2} {:>8.1} {:>7.3}ms", m, us, gb, us * 40.0 / 1000.0);
        }
    }

    if bench_mode {
        eprintln!("=== Cold-L2 (48 MiB flush) Compressor bf16_row_gemv [512, 5120] x 8L (41.94 MB/step) ===");
        eprintln!("{:>4} | {:>10} {:>8} {:>9}", "M", "us/L", "GB/s", "8L ms");
    }
    let comp_bytes = (n_comp * hidden * 2) as f64;
    for &m in &[1usize, 2, 6, 16, 24] {
        let mut ms_v = Vec::with_capacity(iters);
        for _ in 0..iters {
            if bench_mode {
                d_flush.zero_async(stream).unwrap();
            }
            e0.record(stream).unwrap();
            kernels
                .bf16_row_gemv(
                    stream,
                    d_x_router.as_ptr(),
                    d_w_comp.as_ptr(),
                    d_out_bf16.as_ptr(),
                    m,
                    hidden,
                    n_comp,
                    false,
                )
                .unwrap();
            e1.record(stream).unwrap();
            e1.sync().unwrap();
            ms_v.push(e0.elapsed_ms(e1).unwrap());
        }
        if bench_mode {
            ms_v.sort_by(|a, b| a.total_cmp(b));
            let us = ms_v[iters / 2] as f64 * 1000.0;
            let gb = (comp_bytes / 1e9) / (us / 1e6);
            eprintln!("{:>4} | {:>10.2} {:>8.1} {:>7.3}ms", m, us, gb, us * 8.0 / 1000.0);
        }
    }

    e0.destroy().unwrap();
    e1.destroy().unwrap();
    stream.destroy().unwrap();
}

#[test]
fn gpu_mhc_tp2_part_and_sinkhorn_parity() {
    let _gpu = lock_gpu();
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let kernels = CudaExl3Kernels::new(0, 5120, 1152).expect("CudaExl3Kernels::new");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x51C0_414C_2026_0001);

    const HC: usize = 4;
    const STRIDE: usize = dsv4_exl3::MHC_TP2_PART_STRIDE; // 28
    const RMS_EPS: f32 = 1e-6;
    const HC_EPS: f32 = 1e-6;
    const HC_POST_ALPHA: f32 = 2.0;
    const SINKHORN_ITERS: usize = 20;

    let hc_scale: Vec<f32> = vec![0.12, 0.14, 0.11];
    let hc_base: Vec<f32> = (0..24).map(|_| rng.next_f32(-0.5, 0.5)).collect();
    let d_scale = DeviceBuffer::from_slice(&hc_scale).unwrap();
    let d_base = DeviceBuffer::from_slice(&hc_base).unwrap();

    // 1. Standalone `mhc_compute_mixes_tp2_part` + `mhc_sinkhorn_finalize_hc4` across decode,
    //    prefill (`rows=64, 512`), and non-aligned general fallback (`H=96, rows=5`).
    let cases: &[(usize, usize)] = &[
        (96, 5),
        (5120, 1),
        (5120, 2),
        (5120, 4),
        (5120, 6),
        (5120, 8),
        (5120, 12),
        (5120, 16),
        (5120, 24),
        (5120, 32),
        (5120, 64),
        (5120, 512),
    ];
    for &(hidden, rows) in cases {
        let d_full = HC * hidden;
        let d_local = 2 * hidden;
        let residual = rng.bf16_vec(rows * d_full, 0.6);
        let hc_fn_full: Vec<f32> = (0..24 * d_full).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let mut hc_fn_r0 = vec![0.0f32; 24 * d_local];
        let mut hc_fn_r1 = vec![0.0f32; 24 * d_local];
        for m in 0..24 {
            hc_fn_r0[m * d_local..(m + 1) * d_local]
                .copy_from_slice(&hc_fn_full[m * d_full..m * d_full + d_local]);
            hc_fn_r1[m * d_local..(m + 1) * d_local]
                .copy_from_slice(&hc_fn_full[m * d_full + d_local..(m + 1) * d_full]);
        }

        let d_res = DeviceBuffer::from_slice(&residual).unwrap();
        let d_fn_full = DeviceBuffer::from_slice(&hc_fn_full).unwrap();
        let d_fn_r0 = DeviceBuffer::from_slice(&hc_fn_r0).unwrap();
        let d_fn_r1 = DeviceBuffer::from_slice(&hc_fn_r1).unwrap();

        let d_pre_ref = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_post_ref = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_comb_ref = DeviceBuffer::alloc_zeroed(rows * HC * HC * 4).unwrap();
        kernels
            .mhc_compute_mixes(
                stream,
                d_res.as_ptr(),
                d_fn_full.as_ptr(),
                d_scale.as_ptr(),
                d_base.as_ptr(),
                d_pre_ref.as_ptr(),
                d_post_ref.as_ptr(),
                d_comb_ref.as_ptr(),
                rows,
                hidden,
                HC,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();

        let d_part_r0 = DeviceBuffer::alloc_zeroed(rows * STRIDE * 4).unwrap();
        let d_part_r1 = DeviceBuffer::alloc_zeroed(rows * STRIDE * 4).unwrap();
        kernels
            .mhc_compute_mixes_tp2_part(
                stream,
                d_res.as_ptr(),
                d_fn_r0.as_ptr(),
                d_part_r0.as_ptr(),
                rows,
                hidden,
                HC,
                0,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_tp2_part(
                stream,
                d_res.as_ptr(),
                d_fn_r1.as_ptr(),
                d_part_r1.as_ptr(),
                rows,
                hidden,
                HC,
                1,
            )
            .unwrap();
        stream.sync().unwrap();

        let p0: Vec<f32> = d_part_r0.copy_to_vec(rows * STRIDE).unwrap();
        let p1: Vec<f32> = d_part_r1.copy_to_vec(rows * STRIDE).unwrap();
        let mut psum = vec![0.0f32; rows * STRIDE];
        for r in 0..rows {
            for c in 0..STRIDE {
                let idx = r * STRIDE + c;
                if c >= 25 {
                    assert_eq!(p0[idx], 0.0, "rank0 pad non-zero at r={r} c={c}");
                    assert_eq!(p1[idx], 0.0, "rank1 pad non-zero at r={r} c={c}");
                }
                psum[idx] = p0[idx] + p1[idx];
            }
        }
        let d_psum = DeviceBuffer::from_slice(&psum).unwrap();
        let d_pre_got = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_post_got = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_comb_got = DeviceBuffer::alloc_zeroed(rows * HC * HC * 4).unwrap();
        kernels
            .mhc_sinkhorn_finalize_hc4(
                stream,
                d_psum.as_ptr(),
                d_scale.as_ptr(),
                d_base.as_ptr(),
                d_pre_got.as_ptr(),
                d_post_got.as_ptr(),
                d_comb_got.as_ptr(),
                rows,
                hidden,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();
        stream.sync().unwrap();

        let pre_ref: Vec<f32> = d_pre_ref.copy_to_vec(rows * HC).unwrap();
        let post_ref: Vec<f32> = d_post_ref.copy_to_vec(rows * HC).unwrap();
        let comb_ref: Vec<f32> = d_comb_ref.copy_to_vec(rows * HC * HC).unwrap();
        let pre_got: Vec<f32> = d_pre_got.copy_to_vec(rows * HC).unwrap();
        let post_got: Vec<f32> = d_post_got.copy_to_vec(rows * HC).unwrap();
        let comb_got: Vec<f32> = d_comb_got.copy_to_vec(rows * HC * HC).unwrap();

        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let e_pre = max_err(&pre_got, &pre_ref);
        let e_post = max_err(&post_got, &post_ref);
        let e_comb = max_err(&comb_got, &comb_ref);
        assert!(
            e_pre < 1e-5 && e_post < 1e-5 && e_comb < 1e-5,
            "H={hidden} rows={rows}: max_err pre={e_pre:.3e} post={e_post:.3e} comb={e_comb:.3e}"
        );
    }

    // 2. Prefill fused `mhc_post_collapse_norm_and_mixes_tp2_part` (both `res_out != NULL` and `res_out == NULL`).
    for &null_res_out in &[false, true] {
        let hidden = 5120usize;
        let rows = 64usize;
        let d_full = HC * hidden;
        let d_local = 2 * hidden;
        let x = rng.bf16_vec(rows * hidden, 0.5);
        let residual = rng.bf16_vec(rows * d_full, 0.5);
        let norm_w = rng.bf16_vec(hidden, 1.0);
        let comb: Vec<f32> = (0..rows * HC * HC).map(|_| rng.next_f32(0.05, 0.5)).collect();
        let post: Vec<f32> = (0..rows * HC).map(|_| rng.next_f32(0.1, 1.5)).collect();
        let pre: Vec<f32> = (0..rows * HC).map(|_| rng.next_f32(0.1, 0.9)).collect();
        let hc_fn_full: Vec<f32> = (0..24 * d_full).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let mut hc_fn_r0 = vec![0.0f32; 24 * d_local];
        let mut hc_fn_r1 = vec![0.0f32; 24 * d_local];
        for m in 0..24 {
            hc_fn_r0[m * d_local..(m + 1) * d_local]
                .copy_from_slice(&hc_fn_full[m * d_full..m * d_full + d_local]);
            hc_fn_r1[m * d_local..(m + 1) * d_local]
                .copy_from_slice(&hc_fn_full[m * d_full + d_local..(m + 1) * d_full]);
        }

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_res = DeviceBuffer::from_slice(&residual).unwrap();
        let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
        let d_comb = DeviceBuffer::from_slice(&comb).unwrap();
        let d_post = DeviceBuffer::from_slice(&post).unwrap();
        let d_pre = DeviceBuffer::from_slice(&pre).unwrap();
        let d_fn_full = DeviceBuffer::from_slice(&hc_fn_full).unwrap();
        let d_fn_r0 = DeviceBuffer::from_slice(&hc_fn_r0).unwrap();
        let d_fn_r1 = DeviceBuffer::from_slice(&hc_fn_r1).unwrap();

        let d_rout_ref = DeviceBuffer::alloc_zeroed(rows * d_full * 2).unwrap();
        let d_li_ref = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();
        let d_pre_ref = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_post_ref = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_comb_ref = DeviceBuffer::alloc_zeroed(rows * HC * HC * 4).unwrap();
        let rout_ref_ptr = if null_res_out {
            DevicePtr::NULL
        } else {
            d_rout_ref.as_ptr()
        };
        kernels
            .mhc_post_collapse_norm_and_mixes(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                rout_ref_ptr,
                d_li_ref.as_ptr(),
                d_fn_full.as_ptr(),
                d_scale.as_ptr(),
                d_base.as_ptr(),
                d_pre_ref.as_ptr(),
                d_post_ref.as_ptr(),
                d_comb_ref.as_ptr(),
                rows,
                hidden,
                HC,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();

        let d_rout_got = DeviceBuffer::alloc_zeroed(rows * d_full * 2).unwrap();
        let d_li_got = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();
        let d_part_r0 = DeviceBuffer::alloc_zeroed(rows * STRIDE * 4).unwrap();
        let d_part_r1 = DeviceBuffer::alloc_zeroed(rows * STRIDE * 4).unwrap();
        let rout_got_ptr = if null_res_out {
            DevicePtr::NULL
        } else {
            d_rout_got.as_ptr()
        };
        kernels
            .mhc_post_collapse_norm_and_mixes_tp2_part(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                rout_got_ptr,
                d_li_got.as_ptr(),
                d_fn_r0.as_ptr(),
                d_part_r0.as_ptr(),
                rows,
                hidden,
                HC,
                0,
                RMS_EPS,
            )
            .unwrap();
        kernels
            .mhc_post_collapse_norm_and_mixes_tp2_part(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb.as_ptr(),
                d_post.as_ptr(),
                d_pre.as_ptr(),
                d_nw.as_ptr(),
                rout_got_ptr,
                d_li_got.as_ptr(),
                d_fn_r1.as_ptr(),
                d_part_r1.as_ptr(),
                rows,
                hidden,
                HC,
                1,
                RMS_EPS,
            )
            .unwrap();
        stream.sync().unwrap();

        let p0: Vec<f32> = d_part_r0.copy_to_vec(rows * STRIDE).unwrap();
        let p1: Vec<f32> = d_part_r1.copy_to_vec(rows * STRIDE).unwrap();
        let psum: Vec<f32> = p0.iter().zip(p1.iter()).map(|(a, b)| a + b).collect();
        let d_psum = DeviceBuffer::from_slice(&psum).unwrap();
        let d_pre_got = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_post_got = DeviceBuffer::alloc_zeroed(rows * HC * 4).unwrap();
        let d_comb_got = DeviceBuffer::alloc_zeroed(rows * HC * HC * 4).unwrap();
        kernels
            .mhc_sinkhorn_finalize_hc4(
                stream,
                d_psum.as_ptr(),
                d_scale.as_ptr(),
                d_base.as_ptr(),
                d_pre_got.as_ptr(),
                d_post_got.as_ptr(),
                d_comb_got.as_ptr(),
                rows,
                hidden,
                RMS_EPS,
                HC_EPS,
                HC_POST_ALPHA,
                SINKHORN_ITERS,
            )
            .unwrap();
        stream.sync().unwrap();

        if !null_res_out {
            let rout_ref: Vec<bf16> = d_rout_ref.copy_to_vec(rows * d_full).unwrap();
            let rout_got: Vec<bf16> = d_rout_got.copy_to_vec(rows * d_full).unwrap();
            for i in 0..rows * d_full {
                assert_eq!(rout_got[i].to_bits(), rout_ref[i].to_bits());
            }
        }
        let li_ref: Vec<bf16> = d_li_ref.copy_to_vec(rows * hidden).unwrap();
        let li_got: Vec<bf16> = d_li_got.copy_to_vec(rows * hidden).unwrap();
        for i in 0..rows * hidden {
            assert_eq!(li_got[i].to_bits(), li_ref[i].to_bits());
        }
        for (label, a, b) in [
            (
                "pre",
                d_pre_got.copy_to_vec::<f32>(rows * HC).unwrap(),
                d_pre_ref.copy_to_vec::<f32>(rows * HC).unwrap(),
            ),
            (
                "post",
                d_post_got.copy_to_vec::<f32>(rows * HC).unwrap(),
                d_post_ref.copy_to_vec::<f32>(rows * HC).unwrap(),
            ),
            (
                "comb",
                d_comb_got.copy_to_vec::<f32>(rows * HC * HC).unwrap(),
                d_comb_ref.copy_to_vec::<f32>(rows * HC * HC).unwrap(),
            ),
        ] {
            let err = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < 1e-5,
                "prefill fused tp2_part (null_res_out={null_res_out}) {label} max_err={err:.3e}"
            );
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v21_w4d1_router_k2_split_parity_and_cold_l2_bench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        return;
    }
    let _gpu = lock_gpu();

    let bench_mode = std::env::var("DSV4_ROUTER_BENCH").ok().as_deref() == Some("1");
    let kind_names = ["k1_fallback", "k2_split_raw"];

    // 1. Strict 0 B local stack (0/0 spills) & >= 2 CTAs/SM across all production router kernels.
    for &m_rows in &[8usize, 16] {
        for (kind, name) in kind_names.iter().enumerate() {
            let occ = CudaExl3Kernels::router_query_occupancy(kind as i32, m_rows)
                .expect("router_query_occupancy");
            if bench_mode {
                eprintln!(
                    "  [W4-D1 occ] {:<14} M_ROWS={m_rows:<2}: regs={:<3} local={}B static_smem={}B dyn_smem={}B ctas/sm={}",
                    name, occ[0], occ[1], occ[2], occ[3], occ[4]
                );
            }
            assert_eq!(
                occ[1], 0,
                "{name} M_ROWS={m_rows} must have 0 B local stack, got {} B (regs={})",
                occ[1], occ[0]
            );
            assert!(
                occ[4] >= 2,
                "{name} M_ROWS={m_rows} must achieve >= 2 CTAs/SM, got {} (regs={}, smem={}B)",
                occ[4], occ[0], occ[3]
            );
        }
    }
    for &(kind, label) in &[(2i32, "dsv4_topk_split<6>"), (3i32, "dsv4_topk_split<3>")] {
        let occ = CudaExl3Kernels::router_query_occupancy(kind, 8).expect("topk occupancy");
        if bench_mode {
            eprintln!(
                "  [W4-D1 occ] {:<18}: regs={:<3} local={}B static_smem={}B ctas/sm={}",
                label, occ[0], occ[1], occ[2], occ[4]
            );
        }
        assert_eq!(occ[1], 0, "{label} must have 0 B local stack, got {} B", occ[1]);
        assert!(occ[4] >= 2, "{label} must achieve >= 2 CTAs/SM, got {}", occ[4]);
    }

    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x2026_1202_0021_00D1u64);

    // 2. Real V4 backbone parity (H=5120, E=384, topk=6, scale=1.5, bias_vl sentinel) across rows=1..16.
    let hidden = 5120usize;
    let num_experts = 384usize;
    let topk = 6usize;
    let scale = 1.5f32;
    let max_m = 16usize;

    let x_h = rng.bf16_vec(max_m * hidden, 0.25);
    let w_h = rng.bf16_vec(num_experts * hidden, 0.08);
    // Distinct well-spaced biases ensure deterministic top-6 expert ordering against 1e-6 FP32 reassociation.
    let bias_h: Vec<f32> = (0..num_experts)
        .map(|e| ((e * 53 + 17) % num_experts) as f32 * 0.006 - 1.1)
        .collect();
    let bias_vl_h: Vec<f32> = (0..num_experts)
        .map(|e| ((e * 97 + 29) % num_experts) as f32 * 0.006 - 1.1)
        .collect();
    let token_ids_h: Vec<i64> = (0..max_m)
        .map(|r| if r % 3 == 1 { DEFAULT_IMAGE_SENTINEL_LO + (r as i64 % 5) } else { 100 + r as i64 })
        .collect();

    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_h).unwrap();
    let d_bias = DeviceBuffer::from_slice(&bias_h).unwrap();
    let d_bias_vl = DeviceBuffer::from_slice(&bias_vl_h).unwrap();
    let d_tids = DeviceBuffer::from_slice(&token_ids_h).unwrap();
    let d_ids = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();
    let d_ow = DeviceBuffer::alloc_zeroed(max_m * topk * 4).unwrap();

    for &rows in &[1usize, 2, 4, 6, 8, 12, 16] {
        let (ref_ids, ref_w) = router_topk_ref(
            &x_h[..rows * hidden],
            &w_h,
            &bias_h,
            Some(&bias_vl_h),
            Some(&token_ids_h[..rows]),
            DEFAULT_IMAGE_SENTINEL_LO,
            rows,
            num_experts,
            hidden,
            topk,
            scale,
        );

        d_ids.zero_async(stream).unwrap();
        d_ow.zero_async(stream).unwrap();
        kernels
            .router_topk_with_sentinel(
                stream,
                d_x.as_ptr(),
                d_w.as_ptr(),
                d_bias.as_ptr(),
                d_bias_vl.as_ptr(),
                d_tids.as_ptr(),
                DEFAULT_IMAGE_SENTINEL_LO,
                d_ids.as_ptr(),
                d_ow.as_ptr(),
                rows,
                num_experts,
                hidden,
                topk,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();
        let g_ids: Vec<i32> = d_ids.copy_to_vec(rows * topk).unwrap();
        let g_w: Vec<f32> = d_ow.copy_to_vec(rows * topk).unwrap();
        assert_eq!(g_ids, ref_ids, "M2:k2s rows={rows}: top-6 ids mismatch vs CPU ref");
        for i in 0..g_w.len() {
            let err = (g_w[i] - ref_w[i]).abs();
            assert!(
                err <= 5e-4,
                "M2:k2s rows={rows}[{i}]: weight mismatch got={} ref={} err={err:.3e}",
                g_w[i], ref_w[i]
            );
        }
    }

    // 3. Exact tie-breaking (lowest index wins) + NaN -> -1e30 + drafter shape (E=128, topk=3)
    //    exercising both k1 fallback (`H=256`, `k256 == 1`) and k2 split (`H=512`, `k256 == 2`).
    for &d_h in &[256usize, 512] {
        let d_rows = 4usize;
        let d_e = 128usize;
        let d_k = 3usize;
        let z_x = vec![bf16::from_f32(0.0); d_rows * d_h];
        let z_w = vec![bf16::from_f32(0.0); d_e * d_h];
        let mut tie_bias = vec![0.5f32; d_e];
        tie_bias[0] = f32::NAN;
        for b in tie_bias.iter_mut().take(10).skip(1) {
            *b = 2.0; // exact tie across experts 1..=9 -> lowest indices [1, 2, 3] must win
        }
        let d_zx = DeviceBuffer::from_slice(&z_x).unwrap();
        let d_zw = DeviceBuffer::from_slice(&z_w).unwrap();
        let d_tb = DeviceBuffer::from_slice(&tie_bias).unwrap();
        let d_di = DeviceBuffer::alloc_zeroed(d_rows * d_k * 4).unwrap();
        let d_dw = DeviceBuffer::alloc_zeroed(d_rows * d_k * 4).unwrap();
        kernels
            .router_topk_with_sentinel(
                stream,
                d_zx.as_ptr(),
                d_zw.as_ptr(),
                d_tb.as_ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                DEFAULT_IMAGE_SENTINEL_LO,
                d_di.as_ptr(),
                d_dw.as_ptr(),
                d_rows,
                d_e,
                d_h,
                d_k,
                scale,
            )
            .unwrap();
        stream.sync().unwrap();
        let got_ids: Vec<i32> = d_di.copy_to_vec(d_rows * d_k).unwrap();
        let expected: Vec<i32> = [1i32, 2, 3].repeat(d_rows);
        assert_eq!(got_ids, expected, "H={d_h}: NaN/tie-break mismatch on E=128 topk=3");
    }

    // 4. CUDA graph capture & 10-iter bit-exact replay at rows=6 (`M_ROWS=8`) and rows=16 (`M_ROWS=16`).
    for &rows in &[6usize, 16] {
        kernels
            .router_topk_with_sentinel(
                stream, d_x.as_ptr(), d_w.as_ptr(), d_bias.as_ptr(), d_bias_vl.as_ptr(), d_tids.as_ptr(),
                DEFAULT_IMAGE_SENTINEL_LO, d_ids.as_ptr(), d_ow.as_ptr(), rows, num_experts, hidden, topk, scale,
            )
            .unwrap();
        stream.sync().unwrap();
        let eager_ids: Vec<i32> = d_ids.copy_to_vec(rows * topk).unwrap();
        let eager_w: Vec<u32> = d_ow.copy_to_vec::<f32>(rows * topk).unwrap().iter().map(|v| v.to_bits()).collect();

        stream.begin_capture().unwrap();
        kernels
            .router_topk_with_sentinel(
                stream, d_x.as_ptr(), d_w.as_ptr(), d_bias.as_ptr(), d_bias_vl.as_ptr(), d_tids.as_ptr(),
                DEFAULT_IMAGE_SENTINEL_LO, d_ids.as_ptr(), d_ow.as_ptr(), rows, num_experts, hidden, topk, scale,
            )
            .unwrap();
        let graph = stream.end_capture_instantiate().unwrap();
        for _ in 0..10 {
            d_ids.zero_async(stream).unwrap();
            d_ow.zero_async(stream).unwrap();
            graph.launch(stream).unwrap();
        }
        stream.sync().unwrap();
        let g_ids: Vec<i32> = d_ids.copy_to_vec(rows * topk).unwrap();
        let g_w: Vec<u32> = d_ow.copy_to_vec::<f32>(rows * topk).unwrap().iter().map(|v| v.to_bits()).collect();
        assert_eq!(g_ids, eager_ids, "CUDA graph replay rows={rows} ids mismatch");
        assert_eq!(g_w, eager_w, "CUDA graph replay rows={rows} weights mismatch");
        graph.destroy().unwrap();
    }

    // 5. Cold-L2 (48 MiB flush) standalone CUDA-graph router sweep (`DSV4_ROUTER_BENCH=1`).
    if bench_mode {
        let d_flush = DeviceBuffer::alloc_zeroed(48 * 1024 * 1024).expect("48 MiB L2 flush");
        let e0 = CudaEvent::create_with_timing().expect("e0");
        let e1 = CudaEvent::create_with_timing().expect("e1");
        let warmup = 5usize;
        let iters = 25usize;
        let router_bytes = (num_experts * hidden * 2) as f64;

        eprintln!("=== Cold-L2 (48 MiB flush) CUDA-Graph Router M2:k2s Bench: H=5120 E=384 topk=6 (3.93 MB/L) ===");
        eprintln!("{:>3} | {:>9} {:>8} {:>9}", "M", "us/L", "GB/s", "40L_ms");
        for &rows in &[1usize, 2, 4, 6, 8, 12, 16] {
            stream.begin_capture().unwrap();
            kernels
                .router_topk_with_sentinel(
                    stream, d_x.as_ptr(), d_w.as_ptr(), d_bias.as_ptr(), d_bias_vl.as_ptr(), d_tids.as_ptr(),
                    DEFAULT_IMAGE_SENTINEL_LO, d_ids.as_ptr(), d_ow.as_ptr(), rows, num_experts, hidden, topk, scale,
                )
                .unwrap();
            let graph = stream.end_capture_instantiate().unwrap();
            for _ in 0..warmup {
                d_flush.zero_async(stream).unwrap();
                graph.launch(stream).unwrap();
            }
            stream.sync().unwrap();

            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                d_flush.zero_async(stream).unwrap();
                e0.record(stream).unwrap();
                graph.launch(stream).unwrap();
                e1.record(stream).unwrap();
                e1.sync().unwrap();
                times.push(f64::from(e0.elapsed_ms(e1).unwrap()) * 1000.0);
            }
            graph.destroy().unwrap();
            times.sort_by(|a, b| a.total_cmp(b));
            let us = times[iters / 2];
            let gb = (router_bytes / 1e9) / (us / 1e6);
            eprintln!("{:>3} | {:>8.2}u {:>7.1} {:>7.3}ms", rows, us, gb, us * 40.0 / 1000.0);
        }

        e0.destroy().unwrap();
        e1.destroy().unwrap();
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v21_w4p2_hybrid_2band_xrot_ca_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v21_w4p2_hybrid_2band_xrot_ca_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    // 1. Strict occupancy & zero-spill gate across ALL 4 WidthSets & BOTH OBI in {1, 2}:
    //    `smoe_prefill_down_band` (288t, <=112 regs) and `smoe_prefill_tc_down_band` (256t, <=128 regs)
    //    MUST keep 0 B local spills and >= 2 CTAs/SM!
    let var_names = [
        "prefill_gu",
        "prefill_down",
        "prefill_down_band",
        "prefill_tc_down",
        "prefill_tc_down_band",
    ];
    for set_idx in 0..4usize {
        for variant in 0..5usize {
            let obis: &[usize] = if variant == 0 { &[2] } else { &[1, 2] };
            let max_regs = if variant >= 3 { 128 } else { 112 };
            for &obi in obis {
                let occ = CudaExl3Kernels::moe_prefill_query_occupancy(set_idx, variant, obi)
                    .expect("moe_prefill_query_occupancy");
                if set_idx == 2 {
                    eprintln!(
                        "  [w4p2-occ] SET={set_idx} (K<=5) {:<20} obi={obi}: regs={:<3} local={}B static_smem={}B dyn_smem={}B ctas/sm={}",
                        var_names[variant], occ[0], occ[1], occ[2], occ[3], occ[4]
                    );
                }
                assert_eq!(
                    occ[1], 0,
                    "SET={set_idx} {} obi={obi} must have 0 B local spills, got {} B (regs={})",
                    var_names[variant], occ[1], occ[0]
                );
                assert!(
                    occ[4] >= 2,
                    "SET={set_idx} {} obi={obi} must sustain >= 2 CTAs/SM, got {} (regs={}, smem={}B)",
                    var_names[variant], occ[4], occ[0], occ[3]
                );
                assert!(
                    occ[0] <= max_regs,
                    "SET={set_idx} {} obi={obi} regs must stay <= {max_regs}, got {}",
                    var_names[variant], occ[0]
                );
            }
        }
    }

    // 2. Real H=5120 parity across 1-band (M=65), 2-band (M=2048, 20 MiB/band), and 4-band (M=4096,
    //    20 MiB/band) covering uniform (`nr==64` -> `PRT_NLE48==0` fast-exit), Zipf skew (`nr>48` +
    //    `nr<=48` hybrid), mixed K={2,3,4,5}, non-unit suh/svh, reversed perm, padded rows, AND
    //    all 3 shared-expert modes (in-bank, none, and standalone cuBLAS `shared_done == true`).
    let hidden = 5120usize;
    let inter = 256usize;
    let num_experts = 16usize;
    let total_slots = num_experts + 1;
    let topk = 6usize;
    let limit = 10.0f32;
    let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);

    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x2026_1202_0021_4002u64);

    let mut w13_bank = Vec::<i16>::new();
    let mut w2_bank = Vec::<i16>::new();
    let mut off1 = Vec::<i64>::with_capacity(total_slots);
    let mut off3 = Vec::<i64>::with_capacity(total_slots);
    let mut off2 = Vec::<i64>::with_capacity(total_slots);
    let mut k_gu_arr = Vec::<i32>::with_capacity(total_slots);
    let mut k_d_arr = Vec::<i32>::with_capacity(total_slots);
    let mut gu_suh = Vec::<f16>::new();
    let mut gu_svh = Vec::<f16>::new();
    let mut d_suh = Vec::<f16>::new();
    let mut d_svh = Vec::<f16>::new();

    for p in 0..total_slots {
        let kgu = if p == num_experts { 5 } else { 2 + (p % 4) };
        let kd = if p == num_experts { 5 } else { 2 + ((p + 1) % 4) };
        let w1 = rng.trellis_vec(hidden, inter, kgu);
        let w3 = rng.trellis_vec(hidden, inter, kgu);
        let w2 = rng.trellis_vec(inter, hidden, kd);

        let pad1 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad1, 0);
        off1.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w1);

        let pad3 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad3, 0);
        off3.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w3);

        let pad2 = (128 - (w2_bank.len() % 128)) % 128;
        w2_bank.resize(w2_bank.len() + pad2, 0);
        off2.push((w2_bank.len() * 2) as i64);
        w2_bank.extend_from_slice(&w2);

        k_gu_arr.push(kgu as i32);
        k_d_arr.push(kd as i32);
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_svh.extend_from_slice(&rng.f16_vec(inter, 1.25));
        gu_svh.extend_from_slice(&rng.f16_vec(inter, 1.25));
        d_suh.extend_from_slice(&rng.f16_vec(inter, 0.5));
        d_svh.extend_from_slice(&rng.f16_vec(hidden, 1.25));
    }

    let perm: Vec<i64> = (0..num_experts as i64).rev().collect();
    let d_w13 = DeviceBuffer::from_slice(&w13_bank).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_bank).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh).unwrap();
    let d_perm = DeviceBuffer::from_slice(&perm).unwrap();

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

    let max_m = 4096usize;
    let x_h = rng.bf16_vec(max_m * hidden, 0.35);
    let w_h: Vec<f32> = (0..max_m * topk).map(|i| 0.05 + ((i % 7) as f32) * 0.04).collect();
    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_h).unwrap();
    let d_out_ref = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();
    let d_out_got = DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap();

    // Cases: (label, rows, has_shared_slot, skew_routing).
    let cases = [
        ("m65_inbank_skew", 65usize, true, true),
        ("m2048_inbank_skew", 2048usize, true, true),
        ("m2048_noshared_skew", 2048usize, false, true),
        ("m4096_noshared_unif", 4096usize, false, false),
        ("m4096_inbank_unif", 4096usize, true, false),
    ];

    for (label, rows, has_shared_slot, skew) in cases {
        let bank = MoeBankView {
            w13_trellis: d_w13.as_ptr(),
            w2_trellis: d_w2.as_ptr(),
            off1: d_off1.as_ptr(),
            off3: d_off3.as_ptr(),
            off2: d_off2.as_ptr(),
            k_gu: d_kgu.as_ptr(),
            k_d: d_kd.as_ptr(),
            gu_suh: d_gu_suh.as_ptr(),
            gu_svh: d_gu_svh.as_ptr(),
            d_suh: d_d_suh.as_ptr(),
            d_svh: d_d_svh.as_ptr(),
            perm: d_perm.as_ptr(),
            num_experts,
            hidden,
            inter_local: inter,
            has_shared_slot,
        };
        let mut ids_h = Vec::with_capacity(rows * topk);
        let mut pad_h = vec![0u8; rows];
        for r in 0..rows {
            if r == rows - 1 || r == rows / 2 {
                pad_h[r] = 1;
            }
            for j in 0..topk {
                let e = if skew {
                    // Mix heavy experts (>64 runs -> tc_down_band) with light tail experts (<=48 runs -> down_band).
                    if j < 3 {
                        (r + j) % 4
                    } else if j == 3 {
                        4 + ((r * 3) % 6)
                    } else {
                        10 + ((r * 7 + j) % (num_experts - 10))
                    }
                } else {
                    (r * topk + j) % num_experts
                };
                ids_h.push(e as i32);
            }
        }
        let d_ids = DeviceBuffer::from_slice(&ids_h).unwrap();
        let d_pad = DeviceBuffer::from_slice(&pad_h).unwrap();

        // Baseline: `MoePrefillMode::Tc` (untouched origin/main).
        kernels
            .moe_prep_and_grouped_pipe_with_prefill_mode(
                stream, d_x.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(), d_perm.as_ptr(), d_pad.as_ptr(),
                &bank, d_out_ref.as_ptr(), rows, topk, limit, false, false, k_mask, k_mask,
                MoePrefillMode::Tc,
            )
            .unwrap();
        stream.sync().unwrap();
        let ref_bf16: Vec<bf16> = d_out_ref.copy_to_vec(rows * hidden).unwrap();
        let ref_f32: Vec<f32> = ref_bf16.iter().map(|v| v.to_f32()).collect();

        for (mname, mode) in [
            ("TcXrotCa", MoePrefillMode::TcXrotCa),
            ("HybridTwoBand", MoePrefillMode::HybridTwoBand),
            ("HybridTwoBandCa", MoePrefillMode::HybridTwoBandCa),
            ("Auto", MoePrefillMode::Auto),
        ] {
            d_out_got.zero_async(stream).unwrap();
            kernels
                .moe_prep_and_grouped_pipe_with_prefill_mode(
                    stream, d_x.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(), d_perm.as_ptr(), d_pad.as_ptr(),
                    &bank, d_out_got.as_ptr(), rows, topk, limit, false, false, k_mask, k_mask,
                    mode,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_bf16: Vec<bf16> = d_out_got.copy_to_vec(rows * hidden).unwrap();
            let mut max_ulp = 0u32;
            for (idx, (&g, &r)) in got_bf16.iter().zip(ref_bf16.iter()).enumerate() {
                let row = idx / hidden;
                if pad_h[row] != 0 {
                    assert_eq!(g.to_bits(), 0, "{label}/{mname}: padded row {row} must be exact 0");
                }
                if r.to_f32().abs() > 2e-3 {
                    let u = bf16_ulp(g, r);
                    if u > max_ulp {
                        max_ulp = u;
                    }
                }
            }
            assert!(
                max_ulp <= 1,
                "{label}/{mname}: max_ulp={max_ulp} vs Tc (for |r| > 2e-3) exceeded 1 ULP"
            );
            assert_bf16_close(&got_bf16, &ref_f32, 0.02, 0.01, &format!("{label}/{mname} vs Tc"));
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v21_w4p2_prefill_moe_cold_l2_bench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v21_w4p2_prefill_moe_cold_l2_bench (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let bench_mode = std::env::var("DSV4_PREFILL_MOE_BENCH").is_ok();

    let hidden = 5120usize;
    let inter = 1152usize;
    let num_experts = 384usize;
    let total_slots = num_experts + 1;
    let topk = 6usize;
    let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);

    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let e0 = CudaEvent::create_with_timing().expect("e0");
    let e1 = CudaEvent::create_with_timing().expect("e1");
    let d_flush = DeviceBuffer::alloc_zeroed(64 * 1024 * 1024).expect("64 MiB L2 flush");

    // Realistic V4 mixed K={2,3,4,5} bank (192 K2, 96 K3, 64 K4, 32 K5 + 1 K5 shared = 385 experts).
    let mut off1 = Vec::with_capacity(total_slots);
    let mut off3 = Vec::with_capacity(total_slots);
    let mut off2 = Vec::with_capacity(total_slots);
    let mut k_gu_arr = Vec::with_capacity(total_slots);
    let mut k_d_arr = Vec::with_capacity(total_slots);
    let mut b13 = 0usize;
    let mut b2 = 0usize;
    let align256 = |x: usize| (x + 255) & !255;
    for p in 0..total_slots {
        let k = if p == num_experts {
            5usize
        } else if p < 192 {
            2
        } else if p < 288 {
            3
        } else if p < 352 {
            4
        } else {
            5
        };
        let sz13 = (hidden / 16) * (inter / 16) * 32 * k;
        let sz2 = (inter / 16) * (hidden / 16) * 32 * k;
        b13 = align256(b13);
        off1.push(b13 as i64);
        b13 += sz13;
        b13 = align256(b13);
        off3.push(b13 as i64);
        b13 += sz13;
        b2 = align256(b2);
        off2.push(b2 as i64);
        b2 += sz2;
        k_gu_arr.push(k as i32);
        k_d_arr.push(k as i32);
    }

    let d_w13 = DeviceBuffer::alloc_zeroed(b13).expect("d_w13");
    let d_w2 = DeviceBuffer::alloc_zeroed(b2).expect("d_w2");
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let gu_suh_h = vec![f16::from_f32(0.97); total_slots * 2 * hidden];
    let gu_svh_h = vec![f16::from_f32(1.03); total_slots * 2 * inter];
    let d_suh_h = vec![f16::from_f32(0.97); total_slots * inter];
    let d_svh_h = vec![f16::from_f32(0.94); total_slots * hidden];
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh_h).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh_h).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh_h).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh_h).unwrap();

    let bank = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gu_suh.as_ptr(),
        gu_svh: d_gu_svh.as_ptr(),
        d_suh: d_d_suh.as_ptr(),
        d_svh: d_d_svh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: true,
    };

    let max_m = 4096usize;
    let x_h: Vec<bf16> = (0..max_m * hidden)
        .map(|i| bf16::from_f32((((i * 17 + 5) % 61) as f32 - 30.0) * 0.01))
        .collect();
    let w_h = vec![0.25f32; max_m * topk];
    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_h).unwrap();

    // Two routing regimes: uniform (nr=32 for M=2048, 64 for M=4096) and Zipf-skewed (hot multi-run + tail).
    let mut ids_unif = Vec::with_capacity(max_m * topk);
    let mut ids_skew = Vec::with_capacity(max_m * topk);
    for r in 0..max_m {
        for j in 0..topk {
            ids_unif.push(((r * 13 + j * 47) % num_experts) as i32);
            let e_skew = if j < 2 {
                (r * 7 + j * 11) % 32
            } else if j < 4 {
                32 + ((r * 19 + j * 29) % 128)
            } else {
                (r * 31 + j * 53) % num_experts
            };
            ids_skew.push(e_skew as i32);
        }
    }
    let d_ids_unif = DeviceBuffer::from_slice(&ids_unif).unwrap();
    let d_ids_skew = DeviceBuffer::from_slice(&ids_skew).unwrap();

    let modes: [(&str, MoePrefillMode); 5] = [
        ("Legacy", MoePrefillMode::Legacy),
        ("Tc(main)", MoePrefillMode::Tc),
        ("Tc+CA", MoePrefillMode::TcXrotCa),
        ("Hyb2B", MoePrefillMode::HybridTwoBand),
        ("Hyb2B+CA", MoePrefillMode::HybridTwoBandCa),
    ];
    let d_outs: Vec<DeviceBuffer> = (0..modes.len())
        .map(|_| DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap())
        .collect();

    let iters = if bench_mode { 9usize } else { 1usize };
    let m_list: &[usize] = if bench_mode { &[2048, 4096] } else { &[2048] };
    let regimes: &[(&str, &DeviceBuffer)] = if bench_mode {
        &[("unif", &d_ids_unif), ("skew", &d_ids_skew)]
    } else {
        &[("skew", &d_ids_skew)]
    };

    if bench_mode {
        eprintln!(
            "=== W4-P2 Cold-L2 (64 MiB flush) Interleaved Real-Dim Prefill MoE Bench: H=5120 I=1152 E=384+1 ({:.2} GB bank) ===",
            (b13 + b2) as f64 / 1e9
        );
        eprintln!(
            "{:>4} {:>4} | {:>10} {:>10} {:>10} {:>10} {:>10} | {:>9} {:>9} {:>9} {:>9}",
            "M", "dist", "Legacy", "Tc(main)", "Tc+CA", "Hyb2B", "Hyb2B+CA", "dCA_40L", "d2B_40L", "dBoth_40L", "vsLeg_40L"
        );
    }

    for &m in m_list {
        for &(dist_name, d_ids) in regimes {
            if bench_mode {
                for (mi, &(_, mode)) in modes.iter().enumerate() {
                    kernels
                        .moe_prep_and_grouped_pipe_with_prefill_mode(
                            stream, d_x.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(), DevicePtr::NULL, DevicePtr::NULL,
                            &bank, d_outs[mi].as_ptr(), m, topk, 10.0, false, false, k_mask, k_mask, mode,
                        )
                        .unwrap();
                }
                stream.sync().unwrap();
            }

            let mut times: Vec<Vec<f32>> = vec![Vec::with_capacity(iters); modes.len()];
            for it in 0..iters {
                for step in 0..modes.len() {
                    let mi = (it + step) % modes.len();
                    if bench_mode {
                        d_flush.zero_async(stream).unwrap();
                    }
                    e0.record(stream).unwrap();
                    kernels
                        .moe_prep_and_grouped_pipe_with_prefill_mode(
                            stream,
                            d_x.as_ptr(),
                            d_ids.as_ptr(),
                            d_w.as_ptr(),
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            &bank,
                                                        d_outs[mi].as_ptr(),
                            m,
                            topk,
                            10.0,
                            false,
                            false,
                            k_mask,
                            k_mask,
                            modes[mi].1,
                        )
                        .unwrap();
                    e1.record(stream).unwrap();
                    e1.sync().unwrap();
                    times[mi].push(e0.elapsed_ms(e1).unwrap());
                }
            }

            // Parity check on sampled rows across all modes against `Tc(main)`.
            let sample = 16 * hidden;
            let ref_s: Vec<bf16> = d_outs[1].copy_to_vec(sample).unwrap();
            let ref_f32: Vec<f32> = ref_s.iter().map(|v| v.to_f32()).collect();
            for mi in 0..modes.len() {
                if mi == 1 {
                    continue;
                }
                let got_s: Vec<bf16> = d_outs[mi].copy_to_vec(sample).unwrap();
                assert_bf16_close(
                    &got_s,
                    &ref_f32,
                    0.05,
                    0.02,
                    &format!("real-dim {} vs Tc(main) m={m} dist={dist_name}", modes[mi].0),
                );
            }

            if bench_mode {
                let mut med = [0.0f64; 5];
                for mi in 0..modes.len() {
                    times[mi].sort_by(|a, b| a.total_cmp(b));
                    med[mi] = f64::from(times[mi][iters / 2]);
                }
                eprintln!(
                    "{:>4} {:>4} | {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms {:>8.3}ms | {:>+7.1}ms {:>+7.1}ms {:>+7.1}ms {:>+7.1}ms",
                    m,
                    dist_name,
                    med[0],
                    med[1],
                    med[2],
                    med[3],
                    med[4],
                    (med[2] - med[1]) * 40.0,
                    (med[3] - med[1]) * 40.0,
                    (med[4] - med[1]) * 40.0,
                    (med[4] - med[0]) * 40.0,
                );
            }
        }
    }

    e0.destroy().unwrap();
    e1.destroy().unwrap();
    stream.destroy().unwrap();
}

#[test]
fn gpu_v23_w6p2_prefill_moe_parity_and_bench() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v23_w6p2_prefill_moe_parity_and_bench (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    fn bf16_ulp(a: bf16, b: bf16) -> u32 {
        let ord = |x: bf16| -> i32 {
            let bits = x.to_bits() as u32;
            if (bits & 0x8000) != 0 {
                -((bits & 0x7FFF) as i32)
            } else {
                bits as i32
            }
        };
        if a.to_f32().is_nan() || b.to_f32().is_nan() {
            return u32::MAX;
        }
        ord(a).abs_diff(ord(b))
    }

    // 1. Strict occupancy & zero-spill gate across ALL 4 WidthSets & BOTH OBI in {1, 2}:
    //    `smoe_prefill_u_gu` (variant 5) & `smoe_prefill_u_down_band` (variant 6) MUST keep
    //    0 B local spills, <= 128 regs/thread, and >= 2 CTAs/SM!
    for set_idx in 0..4usize {
        for &(variant, vname) in &[(5usize, "prefill_u_gu"), (6usize, "prefill_u_down_band")] {
            let obis: &[usize] = if variant == 5 { &[2] } else { &[1, 2] };
            for &obi in obis {
                let occ = CudaExl3Kernels::moe_prefill_query_occupancy(set_idx, variant, obi)
                    .expect("moe_prefill_query_occupancy");
                if set_idx == 2 {
                    eprintln!(
                        "  [w6p2-occ] SET={set_idx} (K<=5) {:<20} obi={obi}: regs={:<3} local={}B static_smem={}B dyn_smem={}B ctas/sm={}",
                        vname, occ[0], occ[1], occ[2], occ[3], occ[4]
                    );
                }
                assert_eq!(
                    occ[1], 0,
                    "SET={set_idx} {vname} obi={obi} must have 0 B local spills, got {} B (regs={})",
                    occ[1], occ[0]
                );
                assert!(
                    occ[4] >= 2,
                    "SET={set_idx} {vname} obi={obi} must sustain >= 2 CTAs/SM, got {} (regs={}, smem={}B)",
                    occ[4], occ[0], occ[3]
                );
                assert!(
                    occ[0] <= 128,
                    "SET={set_idx} {vname} obi={obi} regs must stay <= 128, got {}",
                    occ[0]
                );
            }
        }
    }

    // 2. Comprehensive parity exercising ALL 4 `M_TILES in {1, 2, 3, 4}` buckets simultaneously
    //    (`nr in 1..16, 17..32, 33..48, 49..64` plus multi-run `>64` splits), mixed K={2,3,4,5},
    //    reversed perm, non-unit suh/svh, padded rows, 1-band (`M=65`) & 2-band (`M=2048`),
    //    and in-bank shared / no-shared / standalone cuBLAS shared!
    let hidden = 5120usize;
    let inter = 256usize;
    let num_experts = 24usize;
    let total_slots = num_experts + 1;
    let topk = 6usize;
    let limit = 10.0f32;
    let k_mask = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);

    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x2026_1203_0023_6002u64);

    let mut w13_bank = Vec::<i16>::new();
    let mut w2_bank = Vec::<i16>::new();
    let mut off1 = Vec::<i64>::with_capacity(total_slots);
    let mut off3 = Vec::<i64>::with_capacity(total_slots);
    let mut off2 = Vec::<i64>::with_capacity(total_slots);
    let mut k_gu_arr = Vec::<i32>::with_capacity(total_slots);
    let mut k_d_arr = Vec::<i32>::with_capacity(total_slots);
    let mut gu_suh = Vec::<f16>::new();
    let mut gu_svh = Vec::<f16>::new();
    let mut d_suh = Vec::<f16>::new();
    let mut d_svh = Vec::<f16>::new();

    for p in 0..total_slots {
        let kgu = if p == num_experts { 5 } else { 2 + (p % 4) };
        let kd = if p == num_experts { 5 } else { 2 + ((p + 2) % 4) };
        let w1 = rng.trellis_vec(hidden, inter, kgu);
        let w3 = rng.trellis_vec(hidden, inter, kgu);
        let w2 = rng.trellis_vec(inter, hidden, kd);

        let pad1 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad1, 0);
        off1.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w1);

        let pad3 = (128 - (w13_bank.len() % 128)) % 128;
        w13_bank.resize(w13_bank.len() + pad3, 0);
        off3.push((w13_bank.len() * 2) as i64);
        w13_bank.extend_from_slice(&w3);

        let pad2 = (128 - (w2_bank.len() % 128)) % 128;
        w2_bank.resize(w2_bank.len() + pad2, 0);
        off2.push((w2_bank.len() * 2) as i64);
        w2_bank.extend_from_slice(&w2);

        k_gu_arr.push(kgu as i32);
        k_d_arr.push(kd as i32);
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_suh.extend_from_slice(&rng.f16_vec(hidden, 0.5));
        gu_svh.extend_from_slice(&rng.f16_vec(inter, 1.25));
        gu_svh.extend_from_slice(&rng.f16_vec(inter, 1.25));
        d_suh.extend_from_slice(&rng.f16_vec(inter, 0.5));
        d_svh.extend_from_slice(&rng.f16_vec(hidden, 1.25));
    }

    let d_w13 = DeviceBuffer::from_slice(&w13_bank).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_bank).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu_arr).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d_arr).unwrap();
    let d_gu_suh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gu_svh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_d_suh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_d_svh = DeviceBuffer::from_slice(&d_svh).unwrap();
    let perm_h: Vec<i64> = (0..num_experts).map(|e| (num_experts - 1 - e) as i64).collect();
    let d_perm = DeviceBuffer::from_slice(&perm_h).unwrap();

    let max_p_rows = 2048usize;
    let x_h = rng.bf16_vec(max_p_rows * hidden, 0.35);
    let w_h: Vec<f32> = (0..max_p_rows * topk)
        .map(|i| 0.1 + 0.05 * ((i % 7) as f32))
        .collect();
    let d_x = DeviceBuffer::from_slice(&x_h).unwrap();
    let d_w = DeviceBuffer::from_slice(&w_h).unwrap();
    let d_out_ref = DeviceBuffer::alloc_zeroed(max_p_rows * hidden * 2).unwrap();
    let d_out_got = DeviceBuffer::alloc_zeroed(max_p_rows * hidden * 2).unwrap();

    // Cases cover all 4 M_TILES buckets (nr=1..16, 17..32, 33..48, 49..64 + >64 splits),
    // 1-band (M=65, M=384) and 2-band (M=2048), with/without shared slot.
    let cases: &[(&str, usize, bool, bool)] = &[
        ("m65_all4buckets_inbank", 65, true, true),
        ("m384_all4buckets_noshared", 384, false, true),
        ("m2048_2band_noshared", 2048, false, true),
        ("m2048_2band_unif_inbank", 2048, true, false),
    ];

    for &(label, rows, has_inbank, skewed) in cases {
        let bank = MoeBankView {
            w13_trellis: d_w13.as_ptr(),
            w2_trellis: d_w2.as_ptr(),
            off1: d_off1.as_ptr(),
            off3: d_off3.as_ptr(),
            off2: d_off2.as_ptr(),
            k_gu: d_kgu.as_ptr(),
            k_d: d_kd.as_ptr(),
            gu_suh: d_gu_suh.as_ptr(),
            gu_svh: d_gu_svh.as_ptr(),
            d_suh: d_d_suh.as_ptr(),
            d_svh: d_d_svh.as_ptr(),
            perm: d_perm.as_ptr(),
            num_experts,
            hidden,
            inter_local: inter,
            has_shared_slot: has_inbank,
        };
        let mut ids_h = Vec::with_capacity(rows * topk);
        let mut pad_h = vec![0u8; rows];
        for r in 0..rows {
            if r % 97 == 13 {
                pad_h[r] = 1;
            }
            for j in 0..topk {
                let e = if skewed {
                    if j == 0 {
                        r % 2 // hot >64 / 49..64 bucket
                    } else if j == 1 {
                        2 + (r % 3) // 33..48 / 49..64 bucket
                    } else if j == 2 {
                        5 + (r % 5) // 17..32 bucket
                    } else {
                        10 + ((r * 7 + j) % (num_experts - 10)) // 1..16 tail bucket
                    }
                } else {
                    (r * topk + j) % num_experts
                };
                ids_h.push(e as i32);
            }
        }
        let d_ids = DeviceBuffer::from_slice(&ids_h).unwrap();
        let d_pad = DeviceBuffer::from_slice(&pad_h).unwrap();

        // Reference: `v21` baseline `MoePrefillMode::HybridTwoBandCa`.
        d_out_ref.zero_async(stream).unwrap();
        kernels
            .moe_prep_and_grouped_pipe_with_prefill_mode(
                stream,
                d_x.as_ptr(),
                d_ids.as_ptr(),
                d_w.as_ptr(),
                d_perm.as_ptr(),
                d_pad.as_ptr(),
                &bank,
                d_out_ref.as_ptr(),
                rows,
                topk,
                limit,
                false,
                false,
                k_mask,
                k_mask,
                MoePrefillMode::HybridTwoBandCa,
            )
            .unwrap();
        stream.sync().unwrap();
        let ref_bf16: Vec<bf16> = d_out_ref.copy_to_vec(rows * hidden).unwrap();
        let ref_f32: Vec<f32> = ref_bf16.iter().map(|v| v.to_f32()).collect();

        for &(mname, mode) in &[
            ("UnifiedTma", MoePrefillMode::UnifiedTma),
            ("Auto", MoePrefillMode::Auto),
        ] {
            d_out_got.zero_async(stream).unwrap();
            kernels
                .moe_prep_and_grouped_pipe_with_prefill_mode(
                    stream,
                    d_x.as_ptr(),
                    d_ids.as_ptr(),
                    d_w.as_ptr(),
                    d_perm.as_ptr(),
                    d_pad.as_ptr(),
                    &bank,
                    d_out_got.as_ptr(),
                    rows,
                    topk,
                    limit,
                    false,
                    false,
                    k_mask,
                    k_mask,
                    mode,
                )
                .unwrap();
            stream.sync().unwrap();
            let got_bf16: Vec<bf16> = d_out_got.copy_to_vec(rows * hidden).unwrap();
            let mut max_ulp = 0u32;
            for (idx, (&g, &r)) in got_bf16.iter().zip(ref_bf16.iter()).enumerate() {
                let row = idx / hidden;
                if pad_h[row] != 0 {
                    assert_eq!(g.to_bits(), 0, "{label}/{mname}: padded row {row} must be exact 0");
                }
                if r.to_f32().abs() > 2e-3 {
                    let u = bf16_ulp(g, r);
                    if u > max_ulp {
                        max_ulp = u;
                    }
                }
            }
            assert!(
                max_ulp <= 1,
                "{label}/{mname}: max_ulp={max_ulp} vs HybridTwoBandCa (|r| > 2e-3) exceeded 1 ULP"
            );
            assert_bf16_close(
                &got_bf16,
                &ref_f32,
                0.02,
                0.01,
                &format!("{label}/{mname} vs HybridTwoBandCa"),
            );
        }
    }

    // 3. Opt-in Cold-L2 Real-Dim A/B Benchmark (`DSV4_W6P2_BENCH=1`, 64 MiB L2 flush):
    //    `H=5120, I=1152, E=384+1`, `M=2048/4096` (`unif` + Zipf `skew`), comparing
    //    `Hyb2B+CA (v21)` vs `UnifiedTma (W6-P2, TC_HS_BATCH=20)`.
    if std::env::var("DSV4_W6P2_BENCH").ok().as_deref() != Some("1") {
        stream.destroy().unwrap();
        return;
    }

    let bench_inter = 1152usize;
    let bench_experts = 384usize;
    let bench_slots = bench_experts + 1;
    let e0 = CudaEvent::create_with_timing().expect("e0");
    let e1 = CudaEvent::create_with_timing().expect("e1");
    let d_flush = DeviceBuffer::alloc_zeroed(64 * 1024 * 1024).expect("64 MiB L2 flush");

    let mut b_off1 = Vec::with_capacity(bench_slots);
    let mut b_off3 = Vec::with_capacity(bench_slots);
    let mut b_off2 = Vec::with_capacity(bench_slots);
    let mut b_kgu = Vec::with_capacity(bench_slots);
    let mut b_kd = Vec::with_capacity(bench_slots);
    let mut b13 = 0usize;
    let mut b2 = 0usize;
    let align256 = |x: usize| (x + 255) & !255;
    for p in 0..bench_slots {
        let k = if p == bench_experts {
            5usize
        } else if p < 192 {
            2
        } else if p < 288 {
            3
        } else if p < 352 {
            4
        } else {
            5
        };
        let sz13 = (hidden / 16) * (bench_inter / 16) * 32 * k;
        let sz2 = (bench_inter / 16) * (hidden / 16) * 32 * k;
        b13 = align256(b13);
        b_off1.push(b13 as i64);
        b13 += sz13;
        b13 = align256(b13);
        b_off3.push(b13 as i64);
        b13 += sz13;
        b2 = align256(b2);
        b_off2.push(b2 as i64);
        b2 += sz2;
        b_kgu.push(k as i32);
        b_kd.push(k as i32);
    }

    let d_bw13 = DeviceBuffer::alloc_zeroed(b13).expect("d_bw13");
    let d_bw2 = DeviceBuffer::alloc_zeroed(b2).expect("d_bw2");
    let d_boff1 = DeviceBuffer::from_slice(&b_off1).unwrap();
    let d_boff3 = DeviceBuffer::from_slice(&b_off3).unwrap();
    let d_boff2 = DeviceBuffer::from_slice(&b_off2).unwrap();
    let d_bkgu = DeviceBuffer::from_slice(&b_kgu).unwrap();
    let d_bkd = DeviceBuffer::from_slice(&b_kd).unwrap();
    let d_bgu_suh = DeviceBuffer::from_slice(&vec![f16::from_f32(0.97); bench_slots * 2 * hidden]).unwrap();
    let d_bgu_svh = DeviceBuffer::from_slice(&vec![f16::from_f32(1.03); bench_slots * 2 * bench_inter]).unwrap();
    let d_bd_suh = DeviceBuffer::from_slice(&vec![f16::from_f32(0.97); bench_slots * bench_inter]).unwrap();
    let d_bd_svh = DeviceBuffer::from_slice(&vec![f16::from_f32(0.94); bench_slots * hidden]).unwrap();

    let b_bank = MoeBankView {
        w13_trellis: d_bw13.as_ptr(),
        w2_trellis: d_bw2.as_ptr(),
        off1: d_boff1.as_ptr(),
        off3: d_boff3.as_ptr(),
        off2: d_boff2.as_ptr(),
        k_gu: d_bkgu.as_ptr(),
        k_d: d_bkd.as_ptr(),
        gu_suh: d_bgu_suh.as_ptr(),
        gu_svh: d_bgu_svh.as_ptr(),
        d_suh: d_bd_suh.as_ptr(),
        d_svh: d_bd_svh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts: bench_experts,
        hidden,
        inter_local: bench_inter,
        has_shared_slot: true,
    };

    let max_m = 4096usize;
    let bx_h: Vec<bf16> = (0..max_m * hidden)
        .map(|i| bf16::from_f32((((i * 17 + 5) % 61) as f32 - 30.0) * 0.01))
        .collect();
    let bw_h = vec![0.25f32; max_m * topk];
    let d_bx = DeviceBuffer::from_slice(&bx_h).unwrap();
    let d_bw = DeviceBuffer::from_slice(&bw_h).unwrap();

    let mut ids_unif = Vec::with_capacity(max_m * topk);
    let mut ids_skew = Vec::with_capacity(max_m * topk);
    for r in 0..max_m {
        for j in 0..topk {
            ids_unif.push(((r * 13 + j * 47) % bench_experts) as i32);
            let e_skew = if j < 2 {
                (r * 7 + j * 11) % 32
            } else if j < 4 {
                32 + ((r * 19 + j * 29) % 128)
            } else {
                (r * 31 + j * 53) % bench_experts
            };
            ids_skew.push(e_skew as i32);
        }
    }
    let d_ids_unif = DeviceBuffer::from_slice(&ids_unif).unwrap();
    let d_ids_skew = DeviceBuffer::from_slice(&ids_skew).unwrap();

    let b_modes: [(&str, MoePrefillMode); 2] = [
        ("Hyb2B+CA(v21)", MoePrefillMode::HybridTwoBandCa),
        ("UnifiedTma", MoePrefillMode::UnifiedTma),
    ];
    let d_bouts: Vec<DeviceBuffer> = (0..b_modes.len())
        .map(|_| DeviceBuffer::alloc_zeroed(max_m * hidden * 2).unwrap())
        .collect();

    eprintln!(
        "=== W6-P2 Cold-L2 (64 MiB flush) Interleaved Real-Dim Prefill MoE Bench: H=5120 I=1152 E=384+1 ({:.2} GB bank) ===",
        (b13 + b2) as f64 / 1e9
    );
    eprintln!(
        "{:>4} {:>4} | {:>13} {:>12} | {:>10}",
        "M", "dist", "Hyb2B+CA(v21)", "UnifiedTma", "dW6P2_40L"
    );

    let iters = 9usize;
    for &m in &[2048usize, 4096usize] {
        for &(dist_name, d_ids) in &[("unif", &d_ids_unif), ("skew", &d_ids_skew)] {
            for (mi, &(_, mode)) in b_modes.iter().enumerate() {
                kernels
                    .moe_prep_and_grouped_pipe_with_prefill_mode(
                        stream,
                        d_bx.as_ptr(),
                        d_ids.as_ptr(),
                        d_bw.as_ptr(),
                        DevicePtr::NULL,
                        DevicePtr::NULL,
                        &b_bank,
                                                d_bouts[mi].as_ptr(),
                        m,
                        topk,
                        10.0,
                        false,
                        false,
                        k_mask,
                        k_mask,
                        mode,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();

            let mut times: Vec<Vec<f32>> = vec![Vec::with_capacity(iters); b_modes.len()];
            for it in 0..iters {
                for step in 0..b_modes.len() {
                    let mi = (it + step) % b_modes.len();
                    d_flush.zero_async(stream).unwrap();
                    e0.record(stream).unwrap();
                    kernels
                        .moe_prep_and_grouped_pipe_with_prefill_mode(
                            stream,
                            d_bx.as_ptr(),
                            d_ids.as_ptr(),
                            d_bw.as_ptr(),
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            &b_bank,
                                                        d_bouts[mi].as_ptr(),
                            m,
                            topk,
                            10.0,
                            false,
                            false,
                            k_mask,
                            k_mask,
                            b_modes[mi].1,
                        )
                        .unwrap();
                    e1.record(stream).unwrap();
                    e1.sync().unwrap();
                    times[mi].push(e0.elapsed_ms(e1).unwrap());
                }
            }

            let sample = 16 * hidden;
            let ref_s: Vec<bf16> = d_bouts[0].copy_to_vec(sample).unwrap();
            let ref_f32: Vec<f32> = ref_s.iter().map(|v| v.to_f32()).collect();
            for mi in 1..b_modes.len() {
                let got_s: Vec<bf16> = d_bouts[mi].copy_to_vec(sample).unwrap();
                assert_bf16_close(
                    &got_s,
                    &ref_f32,
                    0.05,
                    0.02,
                    &format!("w6p2 real-dim {} vs Hyb2B+CA m={m} dist={dist_name}", b_modes[mi].0),
                );
            }

            let mut med = [0.0f64; 2];
            for mi in 0..b_modes.len() {
                times[mi].sort_by(|a, b| a.total_cmp(b));
                med[mi] = f64::from(times[mi][iters / 2]);
            }
            eprintln!(
                "{:>4} {:>4} | {:>11.3}ms {:>10.3}ms | {:>+8.1}ms",
                m,
                dist_name,
                med[0],
                med[1],
                (med[1] - med[0]) * 40.0,
            );
        }
    }

    e0.destroy().unwrap();
    e1.destroy().unwrap();
    stream.destroy().unwrap();
}

// V4 Flash (`0731`) Parity Tests:
// 1. MCG Codebook (`0xCBAC1FED`) K=2 MoE decode & prefill
// 2. `wfmt` FMT=0 (FP8 block-128) & FMT=1 (`e2m3rel32`) decode (`M<=8`), mrow (`M=9..48`), prefill (`M>48`)
// 3. Batched `wo_a` FP8 block-128 (`groups=4`) decode, mrow, prefill
// 4. Hash MoE router (`router_hash_gather`)
// =============================================================================

fn e4m3_to_f32(b: u8) -> f32 {
    let s = (b >> 7) & 1;
    let e = (b >> 3) & 0xF;
    let m = b & 0x7;
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    let sign = if s != 0 { -1.0f32 } else { 1.0f32 };
    if e == 0 {
        sign * (m as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0f32 + (m as f32) / 8.0f32) * 2.0f32.powi((e as i32) - 7)
    }
}

fn e8m0_to_f32_cpu(e8m0: u8) -> f32 {
    if e8m0 == 0 {
        2.0f32.powi(-127)
    } else if e8m0 == 255 {
        f32::NAN
    } else {
        f32::from_bits((e8m0 as u32) << 23)
    }
}

fn pack_wgemm_fp8_chunks(raw: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert_eq!(n % 8, 0);
    assert_eq!(k % 256, 0);
    let ntiles = n / 8;
    let nchunks = k / 256;
    let mut out = vec![0u8; ntiles * nchunks * 2048];
    for tile in 0..ntiles {
        for c in 0..nchunks {
            let chunk_id = tile * nchunks + c;
            for lane in 0..32usize {
                let g = lane >> 2;
                let t = lane & 3;
                let n_idx = tile * 8 + g;
                let k_base = c * 256 + 64 * t;
                for pl in 0..4usize {
                    for word in 0..4usize {
                        let j = 4 * pl + word;
                        let b0 = raw[n_idx * k + k_base + 4 * j];
                        let b2 = raw[n_idx * k + k_base + 4 * j + 1];
                        let b1 = raw[n_idx * k + k_base + 4 * j + 2];
                        let b3 = raw[n_idx * k + k_base + 4 * j + 3];
                        let dst = chunk_id * 2048 + pl * 512 + lane * 16 + word * 4;
                        out[dst] = b0;
                        out[dst + 1] = b1;
                        out[dst + 2] = b2;
                        out[dst + 3] = b3;
                    }
                }
            }
        }
    }
    out
}

fn expand_e8m0_to_marlin_bf16(s_e8m0: &[u8], n: usize, k: usize) -> Vec<u16> {
    let k_blocks = k / 128;
    let mut out = vec![0u16; n * k_blocks];
    for ni in 0..n {
        for kb in 0..k_blocks {
            let e = s_e8m0[(ni / 128) * k_blocks + kb] as u16;
            out[ni * k_blocks + kb] = (e + 120) << 7;
        }
    }
    out
}

fn decode_e2m3_chunk_lane_f32(w: &[u8], sh: &[u8], chunk_id: usize, lane: usize) -> [f32; 64] {
    let mut lo = [0u32; 8];
    let mut es = [0u32; 4];
    for pl in 0..2usize {
        let base = chunk_id * 1536 + pl * 512 + lane * 16;
        for u in 0..4usize {
            lo[pl * 4 + u] = u32::from_le_bytes(w[base + u * 4..base + u * 4 + 4].try_into().unwrap());
        }
    }
    let es_base = chunk_id * 1536 + 2 * 512 + lane * 16;
    for u in 0..4usize {
        es[u] = u32::from_le_bytes(w[es_base + u * 4..es_base + u * 4 + 4].try_into().unwrap());
    }
    let g = lane >> 2;
    let t = lane & 3;
    let sh_off = chunk_id * 64 + g * 8 + 2 * t;
    let sh16 = u16::from_le_bytes([sh[sh_off], sh[sh_off + 1]]);
    let s0 = (sh16 & 0xFF) as u8 as i8 as i32;
    let s1 = ((sh16 >> 8) & 0xFF) as u8 as i8 as i32;
    let m0 = f16::from_bits(((s0 + 19) as u16) << 10).to_f32();
    let m1 = f16::from_bits(((s1 + 19) as u16) << 10).to_f32();
    let k2p10 = f16::from_bits(0x6400).to_f32();

    let mut out = [0.0f32; 64];
    for j in 0..16usize {
        let mult = if j < 8 { m0 } else { m1 };
        let mut vals = [0.0f32; 4];
        for h in 0..2usize {
            let p = 2 * j + h;
            let i = p & 3;
            let q = (p & 7) + if (p & 7) >= 4 { 4 } else { 0 };
            let wv = lo[p >> 2];
            let a = if i < 2 { wv << (7 - 4 * i) } else { wv >> (4 * i - 7) };
            let b = es[p >> 3] << (11 - q);
            let bits = (a & 0x0780_0780) | (b & 0x8800_8800);
            let v_lo = f16::from_bits((bits & 0xFFFF) as u16).to_f32() * k2p10 * mult;
            let v_hi = f16::from_bits((bits >> 16) as u16).to_f32() * k2p10 * mult;
            vals[2 * h] = v_lo;
            vals[2 * h + 1] = v_hi;
        }
        // Match marlin_fp8_dequant order: [0, 2, 1, 3]
        out[4 * j] = vals[0];
        out[4 * j + 1] = vals[2];
        out[4 * j + 2] = vals[1];
        out[4 * j + 3] = vals[3];
    }
    out
}

fn swiglu_clamp_ref(g: f32, u: f32, limit: f32) -> f32 {
    let gc = if limit > 0.0 { g.min(limit) } else { g };
    let uc = if limit > 0.0 { u.clamp(-limit, limit) } else { u };
    (gc / (1.0 + (-gc).exp())) * uc
}

fn exl3_linear_mcg_ref(
    x: &[bf16],
    rows: usize,
    trellis: &[i16],
    suh: &[f16],
    svh: &[f16],
    in_features: usize,
    out_features: usize,
) -> Vec<f32> {
    let w_f16 = exl3_decode_mcg(trellis, in_features, out_features, 2);
    let mut out = vec![0.0f32; rows * out_features];
    for r in 0..rows {
        let mut xh = vec![0.0f32; in_features];
        for k in 0..in_features {
            xh[k] = x[r * in_features + k].to_f32() * suh[k].to_f32();
        }
        had128_blocks_inplace(&mut xh);
        let mut y = vec![0.0f32; out_features];
        for n in 0..out_features {
            let mut acc = 0.0f32;
            for k in 0..in_features {
                acc += xh[k] * w_f16[k * out_features + n].to_f32();
            }
            y[n] = acc;
        }
        had128_blocks_inplace(&mut y);
        for n in 0..out_features {
            out[r * out_features + n] = y[n] * svh[n].to_f32();
        }
    }
    out
}

#[test]
fn gpu_v4_flash_mcg_k2_moe_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mcg_k2_moe_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4D43_4730_3733_3101);

    let num_experts = 4usize;
    let total_experts = num_experts + 1; // + shared slot
    let hidden = 256usize;
    let inter = 256usize;
    let topk = 2usize;
    let k_bits = 2usize;
    let swiglu_limit = 7.0f32;

    let tile_words_gu = (hidden / 16) * (inter / 16) * 16 * k_bits;
    let tile_words_d = (inter / 16) * (hidden / 16) * 16 * k_bits;
    let bytes_gu = (tile_words_gu * 2) as i64;
    let bytes_d = (tile_words_d * 2) as i64;

    let mut w13_tr = Vec::new();
    let mut w2_tr = Vec::new();
    let mut off1 = Vec::with_capacity(total_experts);
    let mut off3 = Vec::with_capacity(total_experts);
    let mut off2 = Vec::with_capacity(total_experts);
    let mut w1_list = Vec::with_capacity(total_experts);
    let mut w3_list = Vec::with_capacity(total_experts);
    let mut w2_list = Vec::with_capacity(total_experts);

    for e in 0..total_experts {
        let w1 = rng.trellis_vec(hidden, inter, k_bits);
        let w3 = rng.trellis_vec(hidden, inter, k_bits);
        let w2 = rng.trellis_vec(inter, hidden, k_bits);
        off1.push((e as i64) * 2 * bytes_gu);
        off3.push((e as i64) * 2 * bytes_gu + bytes_gu);
        off2.push((e as i64) * bytes_d);
        w13_tr.extend_from_slice(&w1);
        w13_tr.extend_from_slice(&w3);
        w2_tr.extend_from_slice(&w2);
        w1_list.push(w1);
        w3_list.push(w3);
        w2_list.push(w2);
    }

    let k_gu = vec![2i32; total_experts];
    let k_d = vec![2i32; total_experts];
    let gu_suh = rng.f16_vec(total_experts * 2 * hidden, 1.0);
    let gu_svh = rng.f16_vec(total_experts * 2 * inter, 1.0);
    let d_suh = rng.f16_vec(total_experts * inter, 1.0);
    let d_svh = rng.f16_vec(total_experts * hidden, 1.0);

    let d_w13 = DeviceBuffer::from_slice(&w13_tr).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_tr).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let d_kgu = DeviceBuffer::from_slice(&k_gu).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_d).unwrap();
    let d_gusuh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gusvh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_dsuh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_dsvh = DeviceBuffer::from_slice(&d_svh).unwrap();

    let bank = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gusuh.as_ptr(),
        gu_svh: d_gusvh.as_ptr(),
        d_suh: d_dsuh.as_ptr(),
        d_svh: d_dsvh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: true,
    };

    for &rows in &[2usize, 64usize] {
        let x = rng.bf16_vec(rows * hidden, 0.4);
        let mut ids = vec![0i32; rows * topk];
        let mut wts = vec![0.0f32; rows * topk];
        for r in 0..rows {
            ids[r * topk] = ((r * 3) % num_experts) as i32;
            ids[r * topk + 1] = ((r * 3 + 1) % num_experts) as i32;
            wts[r * topk] = 0.65;
            wts[r * topk + 1] = 0.35;
        }
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
        let d_wts = DeviceBuffer::from_slice(&wts).unwrap();
        let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

        kernels
            .moe_prep_and_grouped_pipe_with_codebook(
                stream,
                d_x.as_ptr(),
                d_ids.as_ptr(),
                d_wts.as_ptr(),
                DevicePtr::NULL,
                DevicePtr::NULL,
                &bank,
                                d_out.as_ptr(),
                rows,
                topk,
                swiglu_limit,
                true,
                false,
                1u32 << 2,
                1u32 << 2,
                MoePrefillMode::Auto,
                Codebook::Mcg,
            )
            .expect("moe mcg");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();

        // CPU reference
        let mut want = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            for slot in 0..=topk {
                let (e, wt) = if slot < topk {
                    (ids[r * topk + slot] as usize, wts[r * topk + slot])
                } else {
                    (num_experts, 1.0f32)
                };
                let g_off = e * 2 * hidden;
                let u_off = g_off + hidden;
                let gs_off = e * 2 * inter;
                let us_off = gs_off + inter;
                let g = exl3_linear_mcg_ref(
                    xr,
                    1,
                    &w1_list[e],
                    &gu_suh[g_off..g_off + hidden],
                    &gu_svh[gs_off..gs_off + inter],
                    hidden,
                    inter,
                );
                let u = exl3_linear_mcg_ref(
                    xr,
                    1,
                    &w3_list[e],
                    &gu_suh[u_off..u_off + hidden],
                    &gu_svh[us_off..us_off + inter],
                    hidden,
                    inter,
                );
                let act: Vec<bf16> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| bf16::from_f32(swiglu_clamp_ref(gv, uv, swiglu_limit)))
                    .collect();
                let d = exl3_linear_mcg_ref(
                    &act,
                    1,
                    &w2_list[e],
                    &d_suh[e * inter..(e + 1) * inter],
                    &d_svh[e * hidden..(e + 1) * hidden],
                    inter,
                    hidden,
                );
                for h in 0..hidden {
                    want[r * hidden + h] += wt * d[h];
                }
            }
        }
        assert_bf16_close(&got, &want, 0.12, 0.03, &format!("mcg_k2_moe rows={rows}"));
    }
    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_wfmt_fp8_and_e2m3rel32_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_wfmt_fp8_and_e2m3rel32_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x5746_4D54_3037_3331);

    let n = 256usize;
    let k = 512usize;
    let n_blocks = n / 128;
    let k_blocks = k / 128;

    // Generate raw E8M0 block scales in [2^-3 .. 2^1] -> exponent 124..128
    let s_e8m0: Vec<u8> = (0..n_blocks * k_blocks)
        .map(|_| 124u8 + ((rng.next_u64() % 5) as u8))
        .collect();
    let s_marlin = expand_e8m0_to_marlin_bf16(&s_e8m0, n, k);

    // FMT=0: random F8_E4M3 weights (avoid NaN 0x7F/0xFF and extreme exponents)
    let raw_fp8: Vec<u8> = (0..n * k)
        .map(|_| {
            let sign = ((rng.next_u64() & 1) as u8) << 7;
            let exp = 3u8 + ((rng.next_u64() % 7) as u8);
            let man = (rng.next_u64() & 7) as u8;
            sign | (exp << 3) | man
        })
        .collect();
    let wgemm_fp8 = pack_wgemm_fp8_chunks(&raw_fp8, n, k);

    let d_wgemm_fp8 = DeviceBuffer::from_slice(&wgemm_fp8).unwrap();
    let d_raw_fp8 = DeviceBuffer::from_slice(&raw_fp8).unwrap();
    let d_marlin = DeviceBuffer::from_slice(&s_marlin).unwrap();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();

    for &m in &[4usize, 20usize, 64usize] {
        let x = rng.bf16_vec(m * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * n * 2).unwrap();
        let w_ptr = if m <= 48 { d_wgemm_fp8.as_ptr() } else { d_raw_fp8.as_ptr() };

        kernels
            .wfmt_dense_linear(
                stream,
                0,
                w_ptr,
                DevicePtr::NULL,
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                n,
                k,
                DevicePtr::NULL,
            )
            .expect("wfmt_dense_linear fmt=0");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * n).unwrap();

        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let sc = e8m0_to_f32_cpu(s_e8m0[(ni / 128) * k_blocks + (ki / 128)]);
                    let wv = e4m3_to_f32(raw_fp8[ni * k + ki]) * sc;
                    acc += x[mi * k + ki].to_f32() * wv;
                }
                want[mi * n + ni] = acc;
            }
        }
        assert_bf16_close(&got, &want, 0.1, 0.02, &format!("wfmt_fmt0 m={m}"));
    }

    // FMT=1: e2m3rel32 codes + shifts
    let nchunks = (n / 8) * (k / 256);
    let e2m3_w: Vec<u8> = (0..nchunks * 1536).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
    // Keep shift in [-4, 1] so all E2M3 values stay normal & in-range of E4M3
    let e2m3_sh: Vec<u8> = (0..nchunks * 64)
        .map(|_| (-4i8 + ((rng.next_u64() % 6) as i8)) as u8)
        .collect();
    let d_e2m3_w = DeviceBuffer::from_slice(&e2m3_w).unwrap();
    let d_e2m3_sh = DeviceBuffer::from_slice(&e2m3_sh).unwrap();

    // Decode FMT=1 weight matrix on CPU
    let mut w_e2m3_f32 = vec![0.0f32; n * k];
    let nchunks_k = k / 256;
    for tile in 0..(n / 8) {
        for c in 0..nchunks_k {
            let chunk_id = tile * nchunks_k + c;
            for lane in 0..32usize {
                let g = lane >> 2;
                let t = lane & 3;
                let ni = tile * 8 + g;
                let k_base = c * 256 + 64 * t;
                let sc = e8m0_to_f32_cpu(s_e8m0[(ni / 128) * k_blocks + (k_base / 128)]);
                let vals = decode_e2m3_chunk_lane_f32(&e2m3_w, &e2m3_sh, chunk_id, lane);
                for idx in 0..64usize {
                    w_e2m3_f32[ni * k + k_base + idx] = vals[idx] * sc;
                }
            }
        }
    }

    for &m in &[4usize, 20usize, 64usize] {
        let x = rng.bf16_vec(m * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * n * 2).unwrap();
        kernels
            .wfmt_dense_linear(
                stream,
                1,
                d_e2m3_w.as_ptr(),
                d_e2m3_sh.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                n,
                k,
                DevicePtr::NULL,
            )
            .expect("wfmt_dense_linear fmt=1");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * n).unwrap();

        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x[mi * k + ki].to_f32() * w_e2m3_f32[ni * k + ki];
                }
                want[mi * n + ni] = acc;
            }
        }
        assert_bf16_close(&got, &want, 0.1, 0.02, &format!("wfmt_fmt1 m={m}"));
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_wo_a_fp8_block128_batched_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_wo_a_fp8_block128_batched_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x574F_415F_3037_3331);

    let groups = 4usize;
    let n_per_group = 128usize;
    let k = 512usize;
    let k_blocks = k / 128;

    let s_e8m0: Vec<u8> = (0..groups * (n_per_group / 128) * k_blocks)
        .map(|_| 125u8 + ((rng.next_u64() % 4) as u8))
        .collect();
    let s_marlin = expand_e8m0_to_marlin_bf16(&s_e8m0, groups * n_per_group, k);
    let raw_fp8: Vec<u8> = (0..groups * n_per_group * k)
        .map(|_| {
            let sign = ((rng.next_u64() & 1) as u8) << 7;
            let exp = 3u8 + ((rng.next_u64() % 7) as u8);
            let man = (rng.next_u64() & 7) as u8;
            sign | (exp << 3) | man
        })
        .collect();
    let mut wgemm_fp8 = Vec::with_capacity(groups * (n_per_group / 8) * (k / 256) * 2048);
    for g in 0..groups {
        let slice = &raw_fp8[g * n_per_group * k..(g + 1) * n_per_group * k];
        wgemm_fp8.extend_from_slice(&pack_wgemm_fp8_chunks(slice, n_per_group, k));
    }

    let d_wgemm = DeviceBuffer::from_slice(&wgemm_fp8).unwrap();
    let d_raw = DeviceBuffer::from_slice(&raw_fp8).unwrap();
    let d_marlin = DeviceBuffer::from_slice(&s_marlin).unwrap();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();

    for &m in &[4usize, 20usize, 64usize] {
        let x = rng.bf16_vec(m * groups * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * groups * n_per_group * 2).unwrap();

        kernels
            .fp8_block128_batched_linear(
                stream,
                d_wgemm.as_ptr(),
                d_raw.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                groups,
                n_per_group,
                k,
                DevicePtr::NULL,
            )
            .expect("fp8_block128_batched_linear");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * groups * n_per_group).unwrap();

        let mut want = vec![0.0f32; m * groups * n_per_group];
        for mi in 0..m {
            for g in 0..groups {
                for ni in 0..n_per_group {
                    let n_global = g * n_per_group + ni;
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let sc = e8m0_to_f32_cpu(s_e8m0[(n_global / 128) * k_blocks + (ki / 128)]);
                        let wv = e4m3_to_f32(raw_fp8[n_global * k + ki]) * sc;
                        acc += x[(mi * groups + g) * k + ki].to_f32() * wv;
                    }
                    want[(mi * groups + g) * n_per_group + ni] = acc;
                }
            }
        }
        assert_bf16_close(&got, &want, 0.1, 0.02, &format!("wo_a_batched m={m}"));
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_wo_a_e2m3_batched_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_wo_a_e2m3_batched_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x574F_4145_324D_3301);

    let groups = 4usize;
    let n_per_group = 128usize;
    let n_total = groups * n_per_group;
    let k = 512usize;
    let k_blocks = k / 128;

    // Generate FP8 values with exponent 7..=9 so e2m3rel32 represents them with minimal quantization delta.
    let raw_fp8: Vec<u8> = (0..n_total * k)
        .map(|i| {
            let sign = if (i & 1) == 1 { 0x80u8 } else { 0u8 };
            let exp = (7 + ((rng.next_u64() % 3) as u8)) << 3;
            let mant = (rng.next_u64() % 8) as u8;
            sign | exp | mant
        })
        .collect();
    let s_e8m0: Vec<u8> = (0..(n_total / 128) * k_blocks)
        .map(|_| 126 + ((rng.next_u64() % 3) as u8))
        .collect();
    let s_marlin = dsv4_loader::fp8_e8m0_to_marlin_bf16(&s_e8m0, &[n_total / 128, k_blocks], n_total, k);
    let fp8_w = dsv4_loader::Fp8Block128Weight {
        weight: dsv4_loader::HostTensor {
            name: "wo_a.e2m3.test".to_owned(),
            dtype: dsv4_core::DType::F8E4M3,
            shape: vec![n_total, k],
            data: raw_fp8.clone(),
        },
        scale: dsv4_loader::HostTensor {
            name: "wo_a.scale.test".to_owned(),
            dtype: dsv4_core::DType::F8E8M0,
            shape: vec![n_total / 128, k_blocks],
            data: s_e8m0.clone(),
        },
        wgemm_fp8: Vec::new(),
        marlin_scales_bf16: s_marlin.clone(),
    };
    let e2m3_w = dsv4_loader::quantize_fp8_to_e2m3rel32(&fp8_w).unwrap();

    let d_codes = DeviceBuffer::from_slice(&e2m3_w.wgemm_codes).unwrap();
    let d_shifts = DeviceBuffer::from_slice(&e2m3_w.wgemm_shifts).unwrap();
    let d_marlin = DeviceBuffer::from_slice(&s_marlin).unwrap();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();

    for &m in &[1usize, 6, 16, 64] {
        let x = rng.bf16_vec(m * groups * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * groups * n_per_group * 2).unwrap();

        kernels
            .wfmt_batched_linear(
                stream,
                d_codes.as_ptr(),
                d_shifts.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                groups,
                n_per_group,
                k,
                DevicePtr::NULL,
            )
            .expect("wfmt_batched_linear");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * groups * n_per_group).unwrap();

        let mut want = vec![0.0f32; m * groups * n_per_group];
        for mi in 0..m {
            for g in 0..groups {
                for ni in 0..n_per_group {
                    let n_global = g * n_per_group + ni;
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let sc = e8m0_to_f32_cpu(s_e8m0[(n_global / 128) * k_blocks + (ki / 128)]);
                        let wv = e4m3_to_f32(raw_fp8[n_global * k + ki]) * sc;
                        acc += x[(mi * groups + g) * k + ki].to_f32() * wv;
                    }
                    want[(mi * groups + g) * n_per_group + ni] = acc;
                }
            }
        }
        assert_bf16_close(&got, &want, 0.2, 0.03, &format!("wo_a_e2m3_batched m={m}"));
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_router_hash_gather_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_router_hash_gather_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4841_5348_5254_3031);

    let rows = 16usize;
    let hidden = 256usize;
    let vocab_size = 64usize;
    let num_experts = 16usize;
    let top_k = 4usize;
    let routed_scaling_factor = 2.5f32;

    let x = rng.bf16_vec(rows * hidden, 0.5);
    let gate_w = rng.bf16_vec(num_experts * hidden, 0.5);
    let input_ids: Vec<i64> = (0..rows).map(|i| ((i * 7 + 3) % vocab_size) as i64).collect();
    let tid2eid: Vec<i32> = (0..vocab_size * top_k)
        .map(|i| ((i * 5 + 1) % num_experts) as i32)
        .collect();

    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_w = DeviceBuffer::from_slice(&gate_w).unwrap();
    let d_ids = DeviceBuffer::from_slice(&input_ids).unwrap();
    let d_map = DeviceBuffer::from_slice(&tid2eid).unwrap();
    let d_out_ids = DeviceBuffer::alloc_zeroed(rows * top_k * 4).unwrap();
    let d_out_wts = DeviceBuffer::alloc_zeroed(rows * top_k * 4).unwrap();

    kernels
        .router_hash_gather(
            stream,
            d_x.as_ptr(),
            d_w.as_ptr(),
            d_ids.as_ptr(),
            d_map.as_ptr(),
            rows,
            hidden,
            vocab_size,
            num_experts,
            top_k,
            routed_scaling_factor,
            d_out_ids.as_ptr(),
            d_out_wts.as_ptr(),
        )
        .expect("router_hash_gather");
    stream.sync().unwrap();

    let got_ids: Vec<i32> = d_out_ids.copy_to_vec(rows * top_k).unwrap();
    let got_wts: Vec<f32> = d_out_wts.copy_to_vec(rows * top_k).unwrap();

    for m in 0..rows {
        let tid = input_ids[m] as usize;
        let mut raw_w = vec![0.0f32; top_k];
        let mut sum = 0.0f32;
        for j in 0..top_k {
            let eid = tid2eid[tid * top_k + j];
            assert_eq!(got_ids[m * top_k + j], eid, "eid mismatch at ({m}, {j})");
            let mut dot = 0.0f32;
            for h in 0..hidden {
                dot += x[m * hidden + h].to_f32() * gate_w[(eid as usize) * hidden + h].to_f32();
            }
            let softplus = if dot > 20.0 { dot } else { (1.0 + dot.exp()).ln() };
            raw_w[j] = softplus.sqrt();
            sum += raw_w[j];
        }
        let inv = routed_scaling_factor / sum.max(1e-20);
        for j in 0..top_k {
            let want = raw_w[j] * inv;
            let got = got_wts[m * top_k + j];
            let err = (got - want).abs();
            assert!(
                err <= 1e-5,
                "router_hash_gather weight mismatch at ({m}, {j}): got={got} want={want} err={err}"
            );
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_mhc_collapse_norm_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mhc_collapse_norm_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    use dsv4_exl3::Exl3Kernels;
    let stream = CudaStream::create().unwrap();
    let exl3 = CudaExl3Kernels::for_dsv4_flash(0, 1).unwrap();

    let rows = 5usize;
    let hidden = 4096usize;
    let hc_mult = 4usize;
    let eps = 1e-6f32;

    let mut res = Vec::with_capacity(rows * hc_mult * hidden);
    for i in 0..(rows * hc_mult * hidden) {
        let v = (((i * 131 + 17) % 199) as f32 - 99.0) * 0.015;
        res.push(bf16::from_f32(v));
    }
    let mut pre = Vec::with_capacity(rows * hc_mult);
    for t in 0..rows {
        for s in 0..hc_mult {
            pre.push(0.2 + 0.15 * (((t * 3 + s) % 5) as f32));
        }
    }
    let mut norm_w = Vec::with_capacity(hidden);
    for c in 0..hidden {
        norm_w.push(bf16::from_f32(0.8 + 0.01 * ((c % 37) as f32)));
    }

    let d_res = DeviceBuffer::from_slice(&res).unwrap();
    let d_pre = DeviceBuffer::from_slice(&pre).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
    let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

    exl3.mhc_collapse_norm(
        stream,
        d_res.as_ptr(),
        d_pre.as_ptr(),
        d_nw.as_ptr(),
        d_out.as_ptr(),
        rows,
        hidden,
        hc_mult,
        eps,
    )
    .unwrap();
    stream.sync().unwrap();
    let got: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();

    let mut max_err = 0.0f32;
    for t in 0..rows {
        let mut col_bf16 = vec![0.0f32; hidden];
        let mut sq = 0.0f32;
        for c in 0..hidden {
            let mut acc = 0.0f32;
            for s in 0..hc_mult {
                acc += pre[t * hc_mult + s] * res[(t * hc_mult + s) * hidden + c].to_f32();
            }
            let cb = bf16::from_f32(acc).to_f32();
            col_bf16[c] = cb;
            sq += cb * cb;
        }
        let rrms = 1.0f32 / (sq / (hidden as f32) + eps).sqrt();
        for c in 0..hidden {
            let want = bf16::from_f32(col_bf16[c] * rrms * norm_w[c].to_f32()).to_f32();
            let err = (got[t * hidden + c].to_f32() - want).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    assert!(max_err <= 2e-2, "mhc_collapse_norm max_err={max_err}");
    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_mhc_compute_mixes_bf16_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mhc_compute_mixes_bf16_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4D48_4342_4631_3601);

    let hidden = 4096usize;
    let hc = 4usize;
    let d = hc * hidden;
    let mix_rows = hc * (hc + 2);
    let hc_fn_f32: Vec<f32> = rng.bf16_vec(mix_rows * d, 0.25).iter().map(|v| v.to_f32()).collect();
    let hc_fn_bf16: Vec<bf16> = hc_fn_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let hc_fn_q: Vec<f32> = hc_fn_bf16.iter().map(|v| v.to_f32()).collect();
    let hc_scale: Vec<f32> = rng.bf16_vec(3, 0.5).iter().map(|v| v.to_f32()).collect();
    let hc_base: Vec<f32> = rng.bf16_vec(mix_rows, 0.3).iter().map(|v| v.to_f32()).collect();

    let d_fn_f32 = DeviceBuffer::from_slice(&hc_fn_f32).unwrap();
    let d_fn_bf16 = DeviceBuffer::from_slice(&hc_fn_bf16).unwrap();
    let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
    let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

    for &rows in &[1usize, 6, 48, 512] {
        let res = rng.bf16_vec(rows * d, 0.8);
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_pre_f = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_f = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_f = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        let d_pre_b = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_b = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_b = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

        kernels
            .mhc_compute_mixes(
                stream,
                d_res.as_ptr(),
                d_fn_f32.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_f.as_ptr(),
                d_post_f.as_ptr(),
                d_comb_f.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_bf16(
                stream,
                d_res.as_ptr(),
                d_fn_bf16.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_b.as_ptr(),
                d_post_b.as_ptr(),
                d_comb_b.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        stream.sync().unwrap();

        let pre_f: Vec<f32> = d_pre_f.copy_to_vec(rows * hc).unwrap();
        let pre_b: Vec<f32> = d_pre_b.copy_to_vec(rows * hc).unwrap();
        let post_f: Vec<f32> = d_post_f.copy_to_vec(rows * hc).unwrap();
        let post_b: Vec<f32> = d_post_b.copy_to_vec(rows * hc).unwrap();
        let comb_f: Vec<f32> = d_comb_f.copy_to_vec(rows * hc * hc).unwrap();
        let comb_b: Vec<f32> = d_comb_b.copy_to_vec(rows * hc * hc).unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let ep = max_diff(&pre_f, &pre_b);
        let eq = max_diff(&post_f, &post_b);
        let ec = max_diff(&comb_f, &comb_b);
        assert!(
            ep < 5e-3 && eq < 5e-3 && ec < 5e-3,
            "rows={rows} bf16 vs f32 mhc diff too large: pre={ep}, post={eq}, comb={ec}"
        );

        let hc_scale_arr = [hc_scale[0], hc_scale[1], hc_scale[2]];
        let (cpu_pre, _, _) = mhc_compute_mixes_ref(
            &res,
            &hc_fn_q,
            &hc_scale_arr,
            &hc_base,
            rows,
            hidden,
            hc,
            1e-6,
            1e-6,
            2.0,
            20,
        );
        let e_cpu = max_diff(&pre_b, &cpu_pre);
        assert!(e_cpu < 1e-3, "rows={rows} bf16 vs cpu_ref pre diff={e_cpu}");
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_mhc_compute_mixes_bf16_split_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mhc_compute_mixes_bf16_split_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4D48_4353_504C_4954);

    let hidden = 4096usize;
    let hc = 4usize;
    let d = hc * hidden;
    let mix_rows = hc * (hc + 2);
    let hc_fn_bf16 = rng.bf16_vec(mix_rows * d, 0.25);
    let hc_scale: Vec<f32> = rng.bf16_vec(3, 0.5).iter().map(|v| v.to_f32()).collect();
    let hc_base: Vec<f32> = rng.bf16_vec(mix_rows, 0.3).iter().map(|v| v.to_f32()).collect();

    let d_fn_bf16 = DeviceBuffer::from_slice(&hc_fn_bf16).unwrap();
    let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
    let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

    for &rows in &[1usize, 4, 6, 8, 16] {
        let res = rng.bf16_vec(rows * d, 0.8);
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_pre_full = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_full = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_full = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        let d_pre_split = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_split = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_split = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

        kernels
            .mhc_compute_mixes_bf16(
                stream,
                d_res.as_ptr(),
                d_fn_bf16.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_full.as_ptr(),
                d_post_full.as_ptr(),
                d_comb_full.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_bf16_stage(
                stream,
                1,
                d_res.as_ptr(),
                d_fn_bf16.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_split.as_ptr(),
                d_post_split.as_ptr(),
                d_comb_split.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        stream.sync().unwrap();

        let pre_after_s1: Vec<f32> = d_pre_split.copy_to_vec(rows * hc).unwrap();

        kernels
            .mhc_compute_mixes_bf16_stage(
                stream,
                2,
                d_res.as_ptr(),
                d_fn_bf16.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_split.as_ptr(),
                d_post_split.as_ptr(),
                d_comb_split.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        stream.sync().unwrap();

        let pre_full: Vec<f32> = d_pre_full.copy_to_vec(rows * hc).unwrap();
        let pre_split: Vec<f32> = d_pre_split.copy_to_vec(rows * hc).unwrap();
        let post_full: Vec<f32> = d_post_full.copy_to_vec(rows * hc).unwrap();
        let post_split: Vec<f32> = d_post_split.copy_to_vec(rows * hc).unwrap();
        let comb_full: Vec<f32> = d_comb_full.copy_to_vec(rows * hc * hc).unwrap();
        let comb_split: Vec<f32> = d_comb_split.copy_to_vec(rows * hc * hc).unwrap();

        assert_eq!(
            pre_after_s1, pre_split,
            "rows={rows} stage=2 overwrote out_pre"
        );

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let ep = max_diff(&pre_full, &pre_split);
        let eq = max_diff(&post_full, &post_split);
        let ec = max_diff(&comb_full, &comb_split);
        assert!(
            ep < 1e-5 && eq < 1e-5 && ec < 1e-5,
            "rows={rows} split vs full mhc diff: pre={ep}, post={eq}, comb={ec}"
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_e2m1rel32_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_e2m1rel32_parity (no CUDA device)");
        return;
    }
    let kernels = CudaExl3Kernels::new(0, 512, 512).expect("init CudaExl3Kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0xE211_4250_u64);

    let n = 256usize;
    let k = 512usize;
    let k_blocks = k / 128;
    // Exact E2M1 levels in FP8 E4M3: 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 (with s=0 -> zero quantization error).
    let fp8_levels = [0x38u8, 0x3Cu8, 0x40u8, 0x44u8, 0x48u8, 0x4Cu8];
    let raw_fp8: Vec<u8> = (0..(n * k))
        .map(|i| {
            let sign = if (rng.next_u64() & 1) == 1 { 0x80u8 } else { 0u8 };
            sign | fp8_levels[(i + (rng.next_u64() as usize)) % fp8_levels.len()]
        })
        .collect();
    let s_e8m0: Vec<u8> = (0..((n / 128) * k_blocks))
        .map(|_| 126 + ((rng.next_u64() % 3) as u8))
        .collect();
    let s_marlin = dsv4_loader::fp8_e8m0_to_marlin_bf16(&s_e8m0, &[n / 128, k_blocks], n, k);
    let fp8_w = dsv4_loader::Fp8Block128Weight {
        weight: dsv4_loader::HostTensor {
            name: "e2m1.test".to_owned(),
            dtype: dsv4_core::DType::F8E4M3,
            shape: vec![n, k],
            data: raw_fp8.clone(),
        },
        scale: dsv4_loader::HostTensor {
            name: "e2m1.scale".to_owned(),
            dtype: dsv4_core::DType::F8E8M0,
            shape: vec![n / 128, k_blocks],
            data: s_e8m0.clone(),
        },
        wgemm_fp8: Vec::new(),
        marlin_scales_bf16: s_marlin.clone(),
    };
    let e2m1_w = dsv4_loader::quantize_fp8_to_e2m1rel32(&fp8_w).unwrap();
    let d_codes = DeviceBuffer::from_slice(&e2m1_w.wgemm_codes).unwrap();
    let d_shifts = DeviceBuffer::from_slice(&e2m1_w.wgemm_shifts).unwrap();
    let d_marlin = DeviceBuffer::from_slice(&s_marlin).unwrap();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();

    for &m in &[1usize, 4, 8, 16, 64] {
        let x = rng.bf16_vec(m * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * n * 2).unwrap();
        kernels
            .wfmt_dense_linear(
                stream,
                2,
                d_codes.as_ptr(),
                d_shifts.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                n,
                k,
                DevicePtr::NULL,
            )
            .expect("wfmt_dense_linear fmt=2");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * n).unwrap();

        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let sc = e8m0_to_f32_cpu(s_e8m0[(ni / 128) * k_blocks + (ki / 128)]);
                    let wv = e4m3_to_f32(raw_fp8[ni * k + ki]) * sc;
                    acc += x[mi * k + ki].to_f32() * wv;
                }
                want[mi * n + ni] = acc;
            }
        }
        assert_bf16_close(&got, &want, 0.2, 0.03, &format!("wfmt_e2m1 m={m}"));
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_e2m2rel32_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_e2m2rel32_parity (no CUDA device)");
        return;
    }
    let kernels = CudaExl3Kernels::new(0, 512, 512).expect("init CudaExl3Kernels");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0xE222_E222);

    let n = 128usize;
    let k = 512usize;
    let k_blocks = k / 128;
    let mut raw_fp8 = vec![0u8; n * k];
    for (i, dst) in raw_fp8.iter_mut().enumerate() {
        let sign = if (i & 1) == 1 { 0x80u8 } else { 0u8 };
        let codes = [0x38u8, 0x3Cu8, 0x40u8, 0x44u8, 0x48u8, 0x4Cu8, 0x4Eu8];
        *dst = sign | codes[i % codes.len()];
    }
    let s_e8m0: Vec<u8> = (0..(n / 128) * k_blocks)
        .map(|_| 126 + ((rng.next_u64() % 3) as u8))
        .collect();
    let s_marlin = dsv4_loader::fp8_e8m0_to_marlin_bf16(&s_e8m0, &[n / 128, k_blocks], n, k);
    let fp8_w = dsv4_loader::Fp8Block128Weight {
        weight: dsv4_loader::HostTensor {
            name: "e2m2.test".to_owned(),
            dtype: dsv4_core::DType::F8E4M3,
            shape: vec![n, k],
            data: raw_fp8.clone(),
        },
        scale: dsv4_loader::HostTensor {
            name: "e2m2.scale".to_owned(),
            dtype: dsv4_core::DType::F8E8M0,
            shape: vec![n / 128, k_blocks],
            data: s_e8m0.clone(),
        },
        wgemm_fp8: Vec::new(),
        marlin_scales_bf16: s_marlin.clone(),
    };
    let e2m2_w = dsv4_loader::quantize_fp8_to_e2m2rel32(&fp8_w).unwrap();
    let d_codes = DeviceBuffer::from_slice(&e2m2_w.wgemm_codes).unwrap();
    let d_shifts = DeviceBuffer::from_slice(&e2m2_w.wgemm_shifts).unwrap();
    let d_marlin = DeviceBuffer::from_slice(&s_marlin).unwrap();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();

    for &m in &[1usize, 4, 8, 16, 64] {
        let x = rng.bf16_vec(m * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * n * 2).unwrap();
        kernels
            .wfmt_dense_linear(
                stream,
                3,
                d_codes.as_ptr(),
                d_shifts.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                n,
                k,
                DevicePtr::NULL,
            )
            .expect("wfmt_dense_linear fmt=3");
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * n).unwrap();

        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let sc = e8m0_to_f32_cpu(s_e8m0[(ni / 128) * k_blocks + (ki / 128)]);
                    let wv = e4m3_to_f32(raw_fp8[ni * k + ki]) * sc;
                    acc += x[mi * k + ki].to_f32() * wv;
                }
                want[mi * n + ni] = acc;
            }
        }
        assert_bf16_close(&got, &want, 0.2, 0.03, &format!("wfmt_e2m2 m={m}"));
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_rms_norm_split_pair_tail_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_rms_norm_split_pair_tail_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let stream = CudaStream::create().expect("stream");
    let mut rng = Rng::new(0x524E_5350_5441_494C);

    let d0 = 1024usize;
    let d1 = 512usize;
    let w0 = rng.bf16_vec(d0, 1.0);
    let w1 = rng.bf16_vec(d1, 1.0);
    let d_w0 = DeviceBuffer::from_slice(&w0).unwrap();
    let d_w1 = DeviceBuffer::from_slice(&w1).unwrap();

    for &d2 in &[512usize, 1280usize] {
        let stride = d0 + d1 + d2;
        for &rows in &[1usize, 6, 48, 512] {
            let packed = rng.bf16_vec(rows * stride, 1.0);
            let d_packed = DeviceBuffer::from_slice(&packed).unwrap();
            let d_out0_ref = DeviceBuffer::alloc_zeroed(rows * d0 * 2).unwrap();
            let d_out1_ref = DeviceBuffer::alloc_zeroed(rows * d1 * 2).unwrap();
            let d_out0 = DeviceBuffer::alloc_zeroed(rows * d0 * 2).unwrap();
            let d_out1 = DeviceBuffer::alloc_zeroed(rows * d1 * 2).unwrap();
            let d_out2 = DeviceBuffer::alloc_zeroed(rows * d2 * 2).unwrap();

            kernels
                .rms_norm_split_pair(
                    stream,
                    d_packed.as_ptr(),
                    stride,
                    d_w0.as_ptr(),
                    d_out0_ref.as_ptr(),
                    d0,
                    d_w1.as_ptr(),
                    d_out1_ref.as_ptr(),
                    d1,
                    rows,
                    1e-6,
                )
                .unwrap();
            kernels
                .rms_norm_split_pair_tail(
                    stream,
                    d_packed.as_ptr(),
                    stride,
                    d_w0.as_ptr(),
                    d_out0.as_ptr(),
                    d0,
                    d_w1.as_ptr(),
                    d_out1.as_ptr(),
                    d1,
                    d_out2.as_ptr(),
                    d2,
                    rows,
                    1e-6,
                )
                .unwrap();
            stream.sync().unwrap();

            let o0_ref: Vec<u16> = d_out0_ref.copy_to_vec(rows * d0).unwrap();
            let o1_ref: Vec<u16> = d_out1_ref.copy_to_vec(rows * d1).unwrap();
            let o0: Vec<u16> = d_out0.copy_to_vec(rows * d0).unwrap();
            let o1: Vec<u16> = d_out1.copy_to_vec(rows * d1).unwrap();
            let o2: Vec<u16> = d_out2.copy_to_vec(rows * d2).unwrap();

            assert_eq!(o0_ref, o0, "d2={d2} rows={rows} out0 mismatch");
            assert_eq!(o1_ref, o1, "d2={d2} rows={rows} out1 mismatch");
            for r in 0..rows {
                for c in 0..d2 {
                    assert_eq!(
                        o2[r * d2 + c],
                        packed[r * stride + d0 + d1 + c].to_bits(),
                        "d2={d2} rows={rows} tail mismatch at ({r},{c})"
                    );
                }
            }
        }
    }
    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_mhc_compute_mixes_fp8_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mhc_compute_mixes_fp8_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4D48_4346_5038_3031);

    let hidden = 4096usize;
    let hc = 4usize;
    let d = hc * hidden;
    let mix_rows = hc * (hc + 2);
    let hc_fn_f32: Vec<f32> = rng.bf16_vec(mix_rows * d, 0.25).iter().map(|v| v.to_f32()).collect();
    let mut hc_fn_fp8 = Vec::with_capacity(mix_rows * d);
    let mut hc_fn_scale = Vec::with_capacity(mix_rows);
    let mut hc_fn_deq_f32 = Vec::with_capacity(mix_rows * d);
    for r in 0..mix_rows {
        let row = &hc_fn_f32[r * d..(r + 1) * d];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = (amax / 448.0).max(1e-12);
        hc_fn_scale.push(sc);
        for &v in row {
            let q = dsv4_loader::woa_qdq::f32_to_fp8_e4m3fn(v / sc);
            hc_fn_fp8.push(q);
            hc_fn_deq_f32.push(e4m3_to_f32(q) * sc);
        }
    }
    let hc_scale: Vec<f32> = rng.bf16_vec(3, 0.5).iter().map(|v| v.to_f32()).collect();
    let hc_base: Vec<f32> = rng.bf16_vec(mix_rows, 0.3).iter().map(|v| v.to_f32()).collect();

    let d_fn_f32 = DeviceBuffer::from_slice(&hc_fn_deq_f32).unwrap();
    let d_fn_fp8 = DeviceBuffer::from_slice(&hc_fn_fp8).unwrap();
    let d_fn_sc = DeviceBuffer::from_slice(&hc_fn_scale).unwrap();
    let d_sc = DeviceBuffer::from_slice(&hc_scale).unwrap();
    let d_bs = DeviceBuffer::from_slice(&hc_base).unwrap();

    for &rows in &[1usize, 6, 48, 512] {
        let res = rng.bf16_vec(rows * d, 0.8);
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_pre_f = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_f = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_f = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        let d_pre_8 = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_8 = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_8 = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();
        let d_pre_sp = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_sp = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_sp = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

        kernels
            .mhc_compute_mixes(
                stream,
                d_res.as_ptr(),
                d_fn_f32.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_f.as_ptr(),
                d_post_f.as_ptr(),
                d_comb_f.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_fp8_stage(
                stream,
                0,
                d_res.as_ptr(),
                d_fn_fp8.as_ptr(),
                d_fn_sc.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_8.as_ptr(),
                d_post_8.as_ptr(),
                d_comb_8.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_fp8_stage(
                stream,
                1,
                d_res.as_ptr(),
                d_fn_fp8.as_ptr(),
                d_fn_sc.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_sp.as_ptr(),
                d_post_sp.as_ptr(),
                d_comb_sp.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_fp8_stage(
                stream,
                2,
                d_res.as_ptr(),
                d_fn_fp8.as_ptr(),
                d_fn_sc.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_sp.as_ptr(),
                d_post_sp.as_ptr(),
                d_comb_sp.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        stream.sync().unwrap();

        let pre_f: Vec<f32> = d_pre_f.copy_to_vec(rows * hc).unwrap();
        let pre_8: Vec<f32> = d_pre_8.copy_to_vec(rows * hc).unwrap();
        let pre_sp: Vec<f32> = d_pre_sp.copy_to_vec(rows * hc).unwrap();
        let post_f: Vec<f32> = d_post_f.copy_to_vec(rows * hc).unwrap();
        let post_8: Vec<f32> = d_post_8.copy_to_vec(rows * hc).unwrap();
        let post_sp: Vec<f32> = d_post_sp.copy_to_vec(rows * hc).unwrap();
        let comb_f: Vec<f32> = d_comb_f.copy_to_vec(rows * hc * hc).unwrap();
        let comb_8: Vec<f32> = d_comb_8.copy_to_vec(rows * hc * hc).unwrap();
        let comb_sp: Vec<f32> = d_comb_sp.copy_to_vec(rows * hc * hc).unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let ep = max_diff(&pre_f, &pre_8);
        let eq = max_diff(&post_f, &post_8);
        let ec = max_diff(&comb_f, &comb_8);
        assert!(
            ep < 1e-4 && eq < 1e-4 && ec < 1e-4,
            "rows={rows} fp8 vs deq_f32 mhc diff too large: pre={ep}, post={eq}, comb={ec}"
        );
        let sp_p = max_diff(&pre_8, &pre_sp);
        let sp_q = max_diff(&post_8, &post_sp);
        let sp_c = max_diff(&comb_8, &comb_sp);
        assert!(
            sp_p < 1e-5 && sp_q < 1e-5 && sp_c < 1e-5,
            "rows={rows} fp8 split vs full mhc diff too large: pre={sp_p}, post={sp_q}, comb={sp_c}"
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_mhc_post_update_and_mixes_fp8_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_mhc_post_update_and_mixes_fp8_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 1).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x4D48_435F_4650_3846);

    let hidden = 256usize;
    let hc = 4usize;
    let d_in = hc * hidden;
    let mixes = hc * (hc + 2);

    let hc_fn_f32: Vec<f32> = rng
        .bf16_vec(mixes * d_in, 0.25)
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let mut fn_fp8 = Vec::with_capacity(mixes * d_in);
    let mut fn_sc = Vec::with_capacity(mixes);
    for r in 0..mixes {
        let row = &hc_fn_f32[r * d_in..(r + 1) * d_in];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = (amax / 448.0).max(1e-12);
        fn_sc.push(sc);
        for &v in row {
            fn_fp8.push(dsv4_loader::woa_qdq::f32_to_fp8_e4m3fn(v / sc));
        }
    }
    let hc_sc: Vec<f32> = vec![0.05; 3];
    let hc_bs: Vec<f32> = rng
        .bf16_vec(mixes, 0.3)
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let d_fn_fp8 = DeviceBuffer::from_slice(&fn_fp8).unwrap();
    let d_fn_sc = DeviceBuffer::from_slice(&fn_sc).unwrap();
    let d_sc = DeviceBuffer::from_slice(&hc_sc).unwrap();
    let d_bs = DeviceBuffer::from_slice(&hc_bs).unwrap();

    for &rows in &[48usize, 512] {
        let x = rng.bf16_vec(rows * hidden, 0.8);
        let res = rng.bf16_vec(rows * d_in, 0.8);
        let comb: Vec<f32> = rng
            .bf16_vec(rows * hc * hc, 0.4)
            .iter()
            .map(|v| v.to_f32().abs())
            .collect();
        let post: Vec<f32> = rng
            .bf16_vec(rows * hc, 0.5)
            .iter()
            .map(|v| v.to_f32() + 1.0)
            .collect();
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_res = DeviceBuffer::from_slice(&res).unwrap();
        let d_comb_in = DeviceBuffer::from_slice(&comb).unwrap();
        let d_post_in = DeviceBuffer::from_slice(&post).unwrap();

        let d_rout_ref = DeviceBuffer::alloc_zeroed(rows * d_in * 2).unwrap();
        let d_pre_ref = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_ref = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_ref = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

        let d_rout_fused = DeviceBuffer::alloc_zeroed(rows * d_in * 2).unwrap();
        let d_pre_fused = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_post_fused = DeviceBuffer::alloc_zeroed(rows * hc * 4).unwrap();
        let d_comb_fused = DeviceBuffer::alloc_zeroed(rows * hc * hc * 4).unwrap();

        kernels
            .mhc_post_update(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb_in.as_ptr(),
                d_post_in.as_ptr(),
                d_rout_ref.as_ptr(),
                rows,
                hc,
                hidden,
            )
            .unwrap();
        kernels
            .mhc_compute_mixes_fp8_stage(
                stream,
                0,
                d_rout_ref.as_ptr(),
                d_fn_fp8.as_ptr(),
                d_fn_sc.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_ref.as_ptr(),
                d_post_ref.as_ptr(),
                d_comb_ref.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        kernels
            .mhc_post_update_and_mixes_fp8(
                stream,
                d_x.as_ptr(),
                d_res.as_ptr(),
                d_comb_in.as_ptr(),
                d_post_in.as_ptr(),
                d_rout_fused.as_ptr(),
                d_fn_fp8.as_ptr(),
                d_fn_sc.as_ptr(),
                d_sc.as_ptr(),
                d_bs.as_ptr(),
                d_pre_fused.as_ptr(),
                d_post_fused.as_ptr(),
                d_comb_fused.as_ptr(),
                rows,
                hidden,
                hc,
                1e-6,
                1e-6,
                2.0,
                20,
            )
            .unwrap();
        stream.sync().unwrap();

        let rout_ref: Vec<half::bf16> = d_rout_ref.copy_to_vec(rows * d_in).unwrap();
        let rout_fused: Vec<half::bf16> = d_rout_fused.copy_to_vec(rows * d_in).unwrap();
        let max_r = rout_ref
            .iter()
            .zip(rout_fused.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_r < 1e-3, "rows={rows} residual_out diff={max_r}");

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let ep = max_diff(
            &d_pre_ref.copy_to_vec::<f32>(rows * hc).unwrap(),
            &d_pre_fused.copy_to_vec::<f32>(rows * hc).unwrap(),
        );
        let eq = max_diff(
            &d_post_ref.copy_to_vec::<f32>(rows * hc).unwrap(),
            &d_post_fused.copy_to_vec::<f32>(rows * hc).unwrap(),
        );
        let ec = max_diff(
            &d_comb_ref.copy_to_vec::<f32>(rows * hc * hc).unwrap(),
            &d_comb_fused.copy_to_vec::<f32>(rows * hc * hc).unwrap(),
        );
        assert!(
            ep < 1e-4 && eq < 1e-4 && ec < 1e-4,
            "rows={rows} fused mhc_post_update_and_mixes_fp8 diff: pre={ep}, post={eq}, comb={ec}"
        );
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_wgemm_w4_and_m16_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_wgemm_w4_and_m16_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x5734_4D31_365F_4B32);

    // N=1024 -> n_tiles=128 >= 96, so wgemm_w4_kernel<FMT, M16> triggers for M<=16!
    let n = 1024usize;
    let k = 512usize;
    let k_blocks = k / 128;

    let s_e8m0: Vec<u8> = (0..(n / 128) * k_blocks)
        .map(|_| 126u8 + ((rng.next_u64() % 3) as u8))
        .collect();
    let d_e8m0 = DeviceBuffer::from_slice(&s_e8m0).unwrap();
    let marlin = dsv4_loader::fp8_e8m0_to_marlin_bf16(&s_e8m0, &[n / 128, k_blocks], n, k);
    let d_marlin = DeviceBuffer::from_slice(&marlin).unwrap();

    // Exact E2M1 levels in FP8 E4M3 so FMT=0, 1, 2, 3 all represent the weights cleanly.
    let fp8_levels = [0x38u8, 0x3Cu8, 0x40u8, 0x44u8, 0x48u8, 0x4Cu8];
    let raw_fp8: Vec<u8> = (0..(n * k))
        .map(|i| {
            let sign = if (rng.next_u64() & 1) == 1 { 0x80u8 } else { 0u8 };
            sign | fp8_levels[(i + (rng.next_u64() as usize)) % fp8_levels.len()]
        })
        .collect();
    let wgemm_fp8 = pack_wgemm_fp8_chunks(&raw_fp8, n, k);
    let d_fp8 = DeviceBuffer::from_slice(&wgemm_fp8).unwrap();

    let fp8_w = dsv4_loader::Fp8Block128Weight {
        weight: dsv4_loader::HostTensor {
            name: "w4.test".to_owned(),
            dtype: dsv4_core::DType::F8E4M3,
            shape: vec![n, k],
            data: raw_fp8.clone(),
        },
        scale: dsv4_loader::HostTensor {
            name: "w4.scale".to_owned(),
            dtype: dsv4_core::DType::F8E8M0,
            shape: vec![n / 128, k_blocks],
            data: s_e8m0.clone(),
        },
        wgemm_fp8: Vec::new(),
        marlin_scales_bf16: marlin.clone(),
    };
    let e2m3_w = dsv4_loader::quantize_fp8_to_e2m3rel32(&fp8_w).unwrap();
    let e2m1_w = dsv4_loader::quantize_fp8_to_e2m1rel32(&fp8_w).unwrap();
    let e2m2_w = dsv4_loader::quantize_fp8_to_e2m2rel32(&fp8_w).unwrap();

    let d_e2m3_w = DeviceBuffer::from_slice(&e2m3_w.wgemm_codes).unwrap();
    let d_e2m3_sh = DeviceBuffer::from_slice(&e2m3_w.wgemm_shifts).unwrap();
    let d_e2m1_w = DeviceBuffer::from_slice(&e2m1_w.wgemm_codes).unwrap();
    let d_e2m1_sh = DeviceBuffer::from_slice(&e2m1_w.wgemm_shifts).unwrap();
    let d_e2m2_w = DeviceBuffer::from_slice(&e2m2_w.wgemm_codes).unwrap();
    let d_e2m2_sh = DeviceBuffer::from_slice(&e2m2_w.wgemm_shifts).unwrap();

    let mut w_ref = vec![0.0f32; n * k];
    for ni in 0..n {
        for ki in 0..k {
            let sc = e8m0_to_f32_cpu(s_e8m0[(ni / 128) * k_blocks + (ki / 128)]);
            w_ref[ni * k + ki] = e4m3_to_f32(raw_fp8[ni * k + ki]) * sc;
        }
    }

    for &m in &[1usize, 5usize, 8usize, 9usize, 10usize, 16usize] {
        let x = rng.bf16_vec(m * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * n * 2).unwrap();

        let mut want = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    acc += x[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                }
                want[mi * n + ni] = acc;
            }
        }

        for (fmt, d_w, d_s) in [
            (0i32, d_fp8.as_ptr(), DevicePtr::NULL),
            (1i32, d_e2m3_w.as_ptr(), d_e2m3_sh.as_ptr()),
            (2i32, d_e2m1_w.as_ptr(), d_e2m1_sh.as_ptr()),
            (3i32, d_e2m2_w.as_ptr(), d_e2m2_sh.as_ptr()),
        ] {
            kernels
                .wfmt_dense_linear(
                    stream,
                    fmt,
                    d_w,
                    d_s,
                    d_marlin.as_ptr(),
                    d_e8m0.as_ptr(),
                    d_x.as_ptr(),
                    d_y.as_ptr(),
                    m,
                    n,
                    k,
                    DevicePtr::NULL,
                )
                .unwrap_or_else(|e| panic!("wfmt_dense_linear fmt={fmt} m={m} failed: {e}"));
            stream.sync().unwrap();
            let got: Vec<bf16> = d_y.copy_to_vec(m * n).unwrap();
            assert_bf16_close(&got, &want, 0.2, 0.03, &format!("wgemm_w4 fmt={fmt} m={m}"));
        }
    }

    // Also test batched (groups=4, n_per_group=256, k=512 -> n_tiles=128 >= 96) at M=6 and M=10
    let groups = 4usize;
    let npg = 256usize;
    let total_n = groups * npg;
    let b_fp8_w = dsv4_loader::Fp8Block128Weight {
        weight: dsv4_loader::HostTensor {
            name: "w4_batched.test".to_owned(),
            dtype: dsv4_core::DType::F8E4M3,
            shape: vec![total_n, k],
            data: raw_fp8.clone(),
        },
        scale: dsv4_loader::HostTensor {
            name: "w4_batched.scale".to_owned(),
            dtype: dsv4_core::DType::F8E8M0,
            shape: vec![total_n / 128, k_blocks],
            data: s_e8m0.clone(),
        },
        wgemm_fp8: Vec::new(),
        marlin_scales_bf16: marlin.clone(),
    };
    let b_e2m3 = dsv4_loader::quantize_fp8_to_e2m3rel32(&b_fp8_w).unwrap();
    let d_b_w = DeviceBuffer::from_slice(&b_e2m3.wgemm_codes).unwrap();
    let d_b_sh = DeviceBuffer::from_slice(&b_e2m3.wgemm_shifts).unwrap();

    for &m in &[6usize, 10usize] {
        let x = rng.bf16_vec(m * groups * k, 0.5);
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_y = DeviceBuffer::alloc_zeroed(m * total_n * 2).unwrap();
        kernels
            .wfmt_batched_linear_fmt(
                stream,
                1,
                d_b_w.as_ptr(),
                d_b_sh.as_ptr(),
                d_marlin.as_ptr(),
                d_e8m0.as_ptr(),
                d_x.as_ptr(),
                d_y.as_ptr(),
                m,
                groups,
                npg,
                k,
                DevicePtr::NULL,
            )
            .unwrap();
        stream.sync().unwrap();
        let got: Vec<bf16> = d_y.copy_to_vec(m * total_n).unwrap();
        let mut want = vec![0.0f32; m * total_n];
        for mi in 0..m {
            for g_idx in 0..groups {
                for ni_local in 0..npg {
                    let ni = g_idx * npg + ni_local;
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += x[mi * (groups * k) + g_idx * k + ki].to_f32()
                            * w_ref[ni * k + ki];
                    }
                    want[mi * total_n + ni] = acc;
                }
            }
        }
        assert_bf16_close(&got, &want, 0.2, 0.03, &format!("wgemm_w4_batched m={m}"));
    }

    // 3. `wgemm_kw1_kernel` parity on K=512 (batched wo_a: groups=8, N=512, K=512) and K=1024 (wq_b: groups=1, N=1024, K=1024).
    for &(kw1_groups, kw1_npg, kw1_k) in &[(8usize, 512usize, 512usize), (1usize, 1024usize, 1024usize)] {
        let kw1_total_n = kw1_groups * kw1_npg;
        let kw1_k_blocks = kw1_k / 128;
        let kw1_raw: Vec<u8> = (0..(kw1_total_n * kw1_k))
            .map(|_| (((rng.next_u64() & 1) as u8) << 7) | (0x34u8 + ((rng.next_u64() % 8) as u8)))
            .collect();
        let kw1_e8m0: Vec<u8> = (0..((kw1_total_n / 128) * kw1_k_blocks))
            .map(|_| 124u8 + ((rng.next_u64() % 4) as u8))
            .collect();
        let kw1_marlin = dsv4_loader::fp8_e8m0_to_marlin_bf16(
            &kw1_e8m0,
            &[kw1_total_n / 128, kw1_k_blocks],
            kw1_total_n,
            kw1_k,
        );
        let kw1_fp8_w = dsv4_loader::Fp8Block128Weight {
            weight: dsv4_loader::HostTensor {
                name: "w_kw1.test".to_owned(),
                dtype: dsv4_core::DType::F8E4M3,
                shape: vec![kw1_total_n, kw1_k],
                data: kw1_raw,
            },
            scale: dsv4_loader::HostTensor {
                name: "w_kw1.scale".to_owned(),
                dtype: dsv4_core::DType::F8E8M0,
                shape: vec![kw1_total_n / 128, kw1_k_blocks],
                data: kw1_e8m0,
            },
            wgemm_fp8: Vec::new(),
            marlin_scales_bf16: kw1_marlin,
        };
        let kw1_e2m3 = dsv4_loader::quantize_fp8_to_e2m3rel32(&kw1_fp8_w).unwrap();
        let mut kw1_ref = vec![0.0f32; kw1_total_n * kw1_k];
        for ni in 0..kw1_total_n {
            for ki in 0..kw1_k {
                let sc = e8m0_to_f32_cpu(
                    kw1_fp8_w.scale.data[(ni / 128) * kw1_k_blocks + (ki / 128)],
                );
                kw1_ref[ni * kw1_k + ki] =
                    e4m3_to_f32(kw1_fp8_w.weight.data[ni * kw1_k + ki]) * sc;
            }
        }
        let d_kw1_w = DeviceBuffer::from_slice(&kw1_e2m3.wgemm_codes).unwrap();
        let d_kw1_sh = DeviceBuffer::from_slice(&kw1_e2m3.wgemm_shifts).unwrap();
        let d_kw1_marlin = DeviceBuffer::from_slice(&kw1_fp8_w.marlin_scales_bf16).unwrap();
        let d_kw1_e8m0 = DeviceBuffer::from_slice(&kw1_fp8_w.scale.data).unwrap();
        for &m in &[1usize, 6usize, 8usize, 12usize] {
            let x = rng.bf16_vec(m * kw1_groups * kw1_k, 0.35);
            let d_x = DeviceBuffer::from_slice(&x).unwrap();
            let d_y = DeviceBuffer::alloc_zeroed(m * kw1_total_n * 2).unwrap();
            if kw1_groups > 1 {
                kernels
                    .wfmt_batched_linear_fmt(
                        stream,
                        1,
                        d_kw1_w.as_ptr(),
                        d_kw1_sh.as_ptr(),
                        d_kw1_marlin.as_ptr(),
                        d_kw1_e8m0.as_ptr(),
                        d_x.as_ptr(),
                        d_y.as_ptr(),
                        m,
                        kw1_groups,
                        kw1_npg,
                        kw1_k,
                        DevicePtr::NULL,
                    )
                    .unwrap();
            } else {
                kernels
                    .wfmt_dense_linear(
                        stream,
                        1,
                        d_kw1_w.as_ptr(),
                        d_kw1_sh.as_ptr(),
                        d_kw1_marlin.as_ptr(),
                        d_kw1_e8m0.as_ptr(),
                        d_x.as_ptr(),
                        d_y.as_ptr(),
                        m,
                        kw1_k,
                        kw1_npg,
                        DevicePtr::NULL,
                    )
                    .unwrap();
            }
            stream.sync().unwrap();
            let got: Vec<bf16> = d_y.copy_to_vec(m * kw1_total_n).unwrap();
            let mut want = vec![0.0f32; m * kw1_total_n];
            for mi in 0..m {
                for g_idx in 0..kw1_groups {
                    for ni_local in 0..kw1_npg {
                        let ni = g_idx * kw1_npg + ni_local;
                        let mut acc = 0.0f32;
                        for ki in 0..kw1_k {
                            acc += x[mi * (kw1_groups * kw1_k) + g_idx * kw1_k + ki].to_f32()
                                * kw1_ref[ni * kw1_k + ki];
                        }
                        want[mi * kw1_total_n + ni] = acc;
                    }
                }
            }
            assert_bf16_close(
                &got,
                &want,
                0.25,
                0.03,
                &format!("wgemm_kw1 g={kw1_groups} k={kw1_k} m={m}"),
            );
        }
    }

    stream.destroy().unwrap();
}

#[test]
fn gpu_v4_flash_ua2_renorm_and_ua4_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping gpu_v4_flash_ua2_renorm_and_ua4_parity (no CUDA device)");
        return;
    }
    let _gpu = lock_gpu();

    let stream = CudaStream::create().expect("stream");
    let kernels = CudaExl3Kernels::for_dsv4_flash(0, 2).expect("for_dsv4_flash");
    let mut rng = Rng::new(0x5541_3234_524E_4D31);

    let hidden = 256usize;
    let inter = 128usize;
    let num_experts = 10usize;
    let topk = 6usize;
    let swiglu_limit = 10.0f32;

    let mut w1_list = Vec::new();
    let mut w3_list = Vec::new();
    let mut w2_list = Vec::new();
    let tile_words_gu = (hidden / 16) * (inter / 16) * 16 * 2;
    let tile_words_d = (inter / 16) * (hidden / 16) * 16 * 2;
    let bytes_gu = (tile_words_gu * 2) as i64;
    let bytes_d = (tile_words_d * 2) as i64;
    let mut w13_buf = Vec::new();
    let mut w2_buf = Vec::new();
    let mut off1 = Vec::new();
    let mut off3 = Vec::new();
    let mut off2 = Vec::new();
    for e in 0..num_experts {
        let w1 = rng.trellis_vec(hidden, inter, 2);
        let w3 = rng.trellis_vec(hidden, inter, 2);
        let w2 = rng.trellis_vec(inter, hidden, 2);
        off1.push((e as i64) * 2 * bytes_gu);
        off3.push((e as i64) * 2 * bytes_gu + bytes_gu);
        off2.push((e as i64) * bytes_d);
        w13_buf.extend_from_slice(&w1);
        w13_buf.extend_from_slice(&w3);
        w2_buf.extend_from_slice(&w2);
        w1_list.push(w1);
        w3_list.push(w3);
        w2_list.push(w2);
    }
    let gu_suh: Vec<f16> = rng.f16_vec(num_experts * 2 * hidden, 1.0);
    let gu_svh: Vec<f16> = rng.f16_vec(num_experts * 2 * inter, 1.0);
    let d_suh: Vec<f16> = rng.f16_vec(num_experts * inter, 1.0);
    let d_svh: Vec<f16> = rng.f16_vec(num_experts * hidden, 1.0);

    let d_w13 = DeviceBuffer::from_slice(&w13_buf).unwrap();
    let d_w2 = DeviceBuffer::from_slice(&w2_buf).unwrap();
    let d_off1 = DeviceBuffer::from_slice(&off1).unwrap();
    let d_off3 = DeviceBuffer::from_slice(&off3).unwrap();
    let d_off2 = DeviceBuffer::from_slice(&off2).unwrap();
    let k_vals = vec![2i32; num_experts];
    let d_kgu = DeviceBuffer::from_slice(&k_vals).unwrap();
    let d_kd = DeviceBuffer::from_slice(&k_vals).unwrap();
    let d_gusuh = DeviceBuffer::from_slice(&gu_suh).unwrap();
    let d_gusvh = DeviceBuffer::from_slice(&gu_svh).unwrap();
    let d_dsuh = DeviceBuffer::from_slice(&d_suh).unwrap();
    let d_dsvh = DeviceBuffer::from_slice(&d_svh).unwrap();

    let bank = MoeBankView {
        w13_trellis: d_w13.as_ptr(),
        w2_trellis: d_w2.as_ptr(),
        off1: d_off1.as_ptr(),
        off3: d_off3.as_ptr(),
        off2: d_off2.as_ptr(),
        k_gu: d_kgu.as_ptr(),
        k_d: d_kd.as_ptr(),
        gu_suh: d_gusuh.as_ptr(),
        gu_svh: d_gusvh.as_ptr(),
        d_suh: d_dsuh.as_ptr(),
        d_svh: d_dsvh.as_ptr(),
        perm: DevicePtr::NULL,
        num_experts,
        hidden,
        inter_local: inter,
        has_shared_slot: false,
    };

    // Row 0: [0, 1, 2, 3, 4, 8] -> j=4 (4) is in row 1's [0..4], j=5 (8) is singleton!
    // Row 1: [0, 1, 2, 4, 7, 9] -> j=4 (7) and j=5 (9) are singletons!
    let rows = 2usize;
    let x = rng.bf16_vec(rows * hidden, 0.4);
    let add_in = rng.bf16_vec(rows * hidden, 0.25);
    let ids: Vec<i32> = vec![0, 1, 2, 3, 4, 8, 0, 1, 2, 4, 7, 9];
    let wts: Vec<f32> = vec![
        0.30, 0.25, 0.20, 0.12, 0.08, 0.05,
        0.30, 0.25, 0.20, 0.12, 0.08, 0.05,
    ];
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let d_add = DeviceBuffer::from_slice(&add_in).unwrap();
    let d_ids = DeviceBuffer::from_slice(&ids).unwrap();
    let d_wts = DeviceBuffer::from_slice(&wts).unwrap();
    let d_out = DeviceBuffer::alloc_zeroed(rows * hidden * 2).unwrap();

    for &mode in &[1i32, 1i32 | 8i32, 4i32 | 8i32] {
        kernels
            .moe_prep_and_grouped_pipe_v4(
                stream,
                d_x.as_ptr(),
                d_ids.as_ptr(),
                d_wts.as_ptr(),
                DevicePtr::NULL,
                &bank,
                d_out.as_ptr(),
                d_add.as_ptr(),
                rows,
                topk,
                swiglu_limit,
                false,
                mode,
                Codebook::Mcg,
            )
            .unwrap();
        stream.sync().unwrap();
        let got: Vec<bf16> = d_out.copy_to_vec(rows * hidden).unwrap();

        let base_mode = mode & 0x7;
        let use_renorm = (mode & 8) != 0;
        let mut want = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let drop_from = if base_mode >= 3 { 4 } else { 5 };
            let core_k = if base_mode == 4 { 4 } else { topk };
            let mut kept = [true; 6];
            let mut sum_all = 0.0f32;
            let mut sum_kept = 0.0f32;
            for j in 0..topk {
                sum_all += wts[r * topk + j];
                if j >= drop_from {
                    let id = ids[r * topk + j];
                    let other = 1 - r;
                    kept[j] = (0..core_k).any(|j2| ids[other * topk + j2] == id);
                }
                if kept[j] {
                    sum_kept += wts[r * topk + j];
                }
            }
            let renorm = if use_renorm { sum_all / sum_kept } else { 1.0 };
            for h in 0..hidden {
                want[r * hidden + h] = add_in[r * hidden + h].to_f32();
            }
            for slot in 0..topk {
                if !kept[slot] {
                    continue;
                }
                let e = ids[r * topk + slot] as usize;
                let wt = wts[r * topk + slot] * renorm;
                let g_off = e * 2 * hidden;
                let u_off = g_off + hidden;
                let gs_off = e * 2 * inter;
                let us_off = gs_off + inter;
                let g = exl3_linear_mcg_ref(
                    xr,
                    1,
                    &w1_list[e],
                    &gu_suh[g_off..g_off + hidden],
                    &gu_svh[gs_off..gs_off + inter],
                    hidden,
                    inter,
                );
                let u = exl3_linear_mcg_ref(
                    xr,
                    1,
                    &w3_list[e],
                    &gu_suh[u_off..u_off + hidden],
                    &gu_svh[us_off..us_off + inter],
                    hidden,
                    inter,
                );
                let act: Vec<bf16> = g
                    .iter()
                    .zip(u.iter())
                    .map(|(&gv, &uv)| bf16::from_f32(swiglu_clamp_ref(gv, uv, swiglu_limit)))
                    .collect();
                let d = exl3_linear_mcg_ref(
                    &act,
                    1,
                    &w2_list[e],
                    &d_suh[e * inter..(e + 1) * inter],
                    &d_svh[e * hidden..(e + 1) * hidden],
                    inter,
                    hidden,
                );
                for h in 0..hidden {
                    want[r * hidden + h] += wt * d[h];
                }
            }
        }
        assert_bf16_close(&got, &want, 0.12, 0.03, &format!("ua_renorm mode={mode}"));
    }
    stream.destroy().unwrap();
}
