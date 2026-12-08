// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::{free_loopback_addr, DevBuf, OwnedStream, LOOPBACK_LOCK};
use crate::*;
use dsv4_core::{DType, DevicePtr};
use half::bf16;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

fn fp8_e4m3_to_f32_cpu(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0x0f && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_reference_markov_walk(
    base_logits: &[bf16],
    step0_bias: Option<&[bf16]>,
    anchors: &[u32],
    embed: &[bf16],
    head_bf16: Option<&[bf16]>,
    head_fp8: Option<(&[u8], &[f32])>,
    req_n_spec: &[usize],
    req_row_offsets: &[usize],
    num_reqs: usize,
    max_n_spec: usize,
    rank_dim: usize,
    vocab_size: usize,
) -> (Vec<u32>, Vec<f32>) {
    let mut out_tok = vec![0u32; num_reqs * max_n_spec];
    let mut out_lqm = vec![0.0f32; num_reqs * max_n_spec];
    let mut prev = anchors.to_vec();

    for step in 0..max_n_spec {
        for r in 0..num_reqs {
            let out_idx = r * max_n_spec + step;
            if step >= req_n_spec[r] {
                out_tok[out_idx] = 0;
                out_lqm[out_idx] = 0.0;
                continue;
            }
            let row = req_row_offsets[r] + step;
            let base_row = &base_logits[row * vocab_size..(row + 1) * vocab_size];
            let mut logits = vec![0.0f32; vocab_size];
            if step == 0 && step0_bias.is_some() {
                let bias_row = &step0_bias.unwrap()[r * vocab_size..(r + 1) * vocab_size];
                for v in 0..vocab_size {
                    logits[v] = base_row[v].to_f32() + bias_row[v].to_f32();
                }
            } else {
                let tk = (prev[r] as usize).min(vocab_size - 1);
                let emb_row = &embed[tk * rank_dim..(tk + 1) * rank_dim];
                for v in 0..vocab_size {
                    let mut dot = 0.0f32;
                    if let Some(hb) = head_bf16 {
                        let wrow = &hb[v * rank_dim..(v + 1) * rank_dim];
                        for k in 0..rank_dim {
                            dot += wrow[k].to_f32() * emb_row[k].to_f32();
                        }
                    } else if let Some((hf, sc)) = head_fp8 {
                        let wrow = &hf[v * rank_dim..(v + 1) * rank_dim];
                        for k in 0..rank_dim {
                            dot += fp8_e4m3_to_f32_cpu(wrow[k]) * emb_row[k].to_f32();
                        }
                        dot *= sc[v];
                    }
                    let bias_bf16 = bf16::from_f32(dot).to_f32();
                    logits[v] = base_row[v].to_f32() + bias_bf16;
                }
            }

            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = u32::MAX;
            for (v, &lv) in logits.iter().enumerate() {
                if lv > best_v || (lv == best_v && (v as u32) < best_id) {
                    best_v = lv;
                    best_id = v as u32;
                }
            }
            let max_d = f64::from(best_v);
            let mut sum_exp = 0.0f64;
            for &lv in &logits {
                sum_exp += (f64::from(lv) - max_d).exp();
            }
            let full_lse = (max_d + sum_exp.ln()) as f32;
            out_tok[out_idx] = best_id;
            out_lqm[out_idx] = best_v - full_lse;
            prev[r] = best_id;
        }
    }
    (out_tok, out_lqm)
}

#[test]
fn noop_markov_walk_bf16_fp8_ragged_and_graph_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping noop_markov_walk_bf16_fp8_ragged_and_graph_parity (no CUDA device)");
        return;
    }
    let comm = NoopComm;
    assert!(comm.supports_markov_walk_greedy());
    let stream = OwnedStream::new();

    let vocab = 2048usize;
    let rank_dim = 256usize;
    let max_n_spec = 5usize;

    // Deterministic synthetic embeddings & BF16/FP8 Markov head with clear unique peaks.
    let embed: Vec<bf16> = (0..vocab * rank_dim)
        .map(|i| {
            let v = (((i.wrapping_mul(37) ^ (i >> 3)) % 97) as f32 - 48.0) * 0.015625;
            bf16::from_f32(v)
        })
        .collect();
    let head_bf16: Vec<bf16> = (0..vocab * rank_dim)
        .map(|i| {
            let v = (((i.wrapping_mul(53) ^ (i >> 5)) % 89) as f32 - 44.0) * 0.015625;
            bf16::from_f32(v)
        })
        .collect();
    // Valid FP8 E4M3 codes (sign=0/1, exp in 1..11, mant in 0..7 => finite non-NaN).
    let head_fp8: Vec<u8> = (0..vocab * rank_dim)
        .map(|i| {
            let sign = ((i.wrapping_mul(17) >> 4) & 1) as u8;
            let exp = (2 + (i.wrapping_mul(29) % 8)) as u8;
            let mant = (i.wrapping_mul(13) & 7) as u8;
            (sign << 7) | (exp << 3) | mant
        })
        .collect();
    let head_scales: Vec<f32> = (0..vocab)
        .map(|v| 0.05 + ((v % 19) as f32) * 0.005)
        .collect();

    let d_embed = DevBuf::new(embed.len() * 2);
    let d_head_bf16 = DevBuf::new(head_bf16.len() * 2);
    let d_head_fp8 = DevBuf::new(head_fp8.len());
    let d_head_scales = DevBuf::new(head_scales.len() * 4);
    d_embed.upload(&embed);
    d_head_bf16.upload(&head_bf16);
    d_head_fp8.upload(&head_fp8);
    d_head_scales.upload(&head_scales);

    // Case 1: B=1, BF16 exact, with precomputed `step0_bias_bf16` (fast Step-0 path).
    {
        let base: Vec<bf16> = (0..max_n_spec * vocab)
            .map(|i| {
                let step = i / vocab;
                let v = i % vocab;
                let peak = if v == (173 + step * 311) % vocab { 6.5 } else { 0.0 };
                bf16::from_f32(peak + ((i % 41) as f32 - 20.0) * 0.0625)
            })
            .collect();
        let s0_bias: Vec<bf16> = (0..vocab)
            .map(|v| {
                let bonus = if v == 819 { 8.0 } else { 0.0 };
                bf16::from_f32(bonus + ((v % 23) as f32 - 11.0) * 0.03125)
            })
            .collect();
        let d_base = DevBuf::new(base.len() * 2);
        let d_s0 = DevBuf::new(s0_bias.len() * 2);
        let d_out_tok = DevBuf::new(max_n_spec * 4);
        let d_out_lqm = DevBuf::new(max_n_spec * 4);
        d_base.upload(&base);
        d_s0.upload(&s0_bias);

        let args = MarkovWalkArgs {
            base_logits_bf16: d_base.ptr,
            step0_bias_bf16: d_s0.ptr,
            anchor_tokens_dev: DevicePtr::NULL,
            markov_embed_bf16: d_embed.ptr,
            markov_head_weights: d_head_bf16.ptr,
            markov_head_scales: DevicePtr::NULL,
            markov_head_int4: false,
            req_n_spec_dev: DevicePtr::NULL,
            req_row_offsets_dev: DevicePtr::NULL,
            out_tokens_dev: d_out_tok.ptr,
            out_log_q_max_dev: d_out_lqm.ptr,
            num_reqs: 1,
            max_n_spec,
            markov_rank: rank_dim,
            vocab_size: vocab,
            vocab_offset: 0,
            local_vocab: vocab,
            max_total_verify_rows: 24,
        };
        comm.markov_walk_greedy(stream.0, &args).unwrap();
        stream.sync();

        let got_tok = d_out_tok.download::<u32>(max_n_spec);
        let got_lqm = d_out_lqm.download::<f32>(max_n_spec);
        let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
            &base,
            Some(&s0_bias),
            &[0u32],
            &embed,
            Some(&head_bf16),
            None,
            &[max_n_spec],
            &[0],
            1,
            max_n_spec,
            rank_dim,
            vocab,
        );
        assert_eq!(got_tok, exp_tok, "TP1 Case1 BF16 tokens mismatch");
        for i in 0..max_n_spec {
            assert!(
                (got_lqm[i] - exp_lqm[i]).abs() < 1e-4,
                "TP1 Case1 log_q_max[{i}] got={} exp={}",
                got_lqm[i],
                exp_lqm[i]
            );
        }
    }

    // Case 2: Ragged EdgeAgent B=6 (`req_n_spec=[5,2,0,4,1,3]`), inline Step 0 (`step0_bias=NULL`),
    // both BF16 exact AND Stage-B FP8 E4M3 + CUDA Graph 3x replay.
    {
        let num_reqs = 6usize;
        let req_n_spec = [5usize, 2, 0, 4, 1, 3];
        let req_n_spec_i32: Vec<i32> = req_n_spec.iter().map(|&x| x as i32).collect();
        let mut req_row_offsets = Vec::with_capacity(num_reqs);
        let mut cur_row = 0usize;
        for &k in &req_n_spec {
            req_row_offsets.push(cur_row);
            cur_row += k;
        }
        let req_row_offsets_i32: Vec<i32> = req_row_offsets.iter().map(|&x| x as i32).collect();
        let total_rows = cur_row;

        let d_nspec = DevBuf::new(num_reqs * 4);
        let d_roffs = DevBuf::new(num_reqs * 4);
        let d_anchors = DevBuf::new(num_reqs * 4);
        let d_base = DevBuf::new(total_rows * vocab * 2);
        let d_out_tok = DevBuf::new(num_reqs * max_n_spec * 4);
        let d_out_lqm = DevBuf::new(num_reqs * max_n_spec * 4);
        d_nspec.upload(&req_n_spec_i32);
        d_roffs.upload(&req_row_offsets_i32);

        for &(use_fp8, label) in &[(false, "BF16"), (true, "FP8")] {
            let args = MarkovWalkArgs {
                base_logits_bf16: d_base.ptr,
                step0_bias_bf16: DevicePtr::NULL,
                anchor_tokens_dev: d_anchors.ptr,
                markov_embed_bf16: d_embed.ptr,
                markov_head_weights: if use_fp8 { d_head_fp8.ptr } else { d_head_bf16.ptr },
                markov_head_scales: if use_fp8 { d_head_scales.ptr } else { DevicePtr::NULL },
                markov_head_int4: false,
                req_n_spec_dev: d_nspec.ptr,
                req_row_offsets_dev: d_roffs.ptr,
                out_tokens_dev: d_out_tok.ptr,
                out_log_q_max_dev: d_out_lqm.ptr,
                num_reqs,
                max_n_spec,
                markov_rank: rank_dim,
                vocab_size: vocab,
                vocab_offset: 0,
                local_vocab: vocab,
                max_total_verify_rows: 24,
            };

            // Capture inside a real CUDA Graph and replay 3 times with distinct inputs!
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "markov_graph_begin",
            )
            .unwrap();
            comm.markov_walk_greedy(stream.0, &args).unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                },
                "markov_graph_end",
            )
            .unwrap();

            for rep in 0..3usize {
                let anchors: Vec<u32> = (0..num_reqs)
                    .map(|r| ((r * 211 + rep * 97 + 13) % vocab) as u32)
                    .collect();
                let base: Vec<bf16> = (0..total_rows * vocab)
                    .map(|i| {
                        let row = i / vocab;
                        let v = i % vocab;
                        let peak = if v == (row * 293 + rep * 151 + 47) % vocab {
                            7.25
                        } else {
                            0.0
                        };
                        bf16::from_f32(peak + (((i + rep * 7) % 31) as f32 - 15.0) * 0.0625)
                    })
                    .collect();
                d_anchors.upload(&anchors);
                d_base.upload(&base);
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                    "markov_graph_launch",
                )
                .unwrap();
                stream.sync();

                let got_tok = d_out_tok.download::<u32>(num_reqs * max_n_spec);
                let got_lqm = d_out_lqm.download::<f32>(num_reqs * max_n_spec);
                let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
                    &base,
                    None,
                    &anchors,
                    &embed,
                    if use_fp8 { None } else { Some(&head_bf16) },
                    if use_fp8 { Some((&head_fp8, &head_scales)) } else { None },
                    &req_n_spec,
                    &req_row_offsets,
                    num_reqs,
                    max_n_spec,
                    rank_dim,
                    vocab,
                );
                assert_eq!(got_tok, exp_tok, "TP1 ragged {label} rep={rep} tokens mismatch");
                for idx in 0..num_reqs * max_n_spec {
                    assert!(
                        (got_lqm[idx] - exp_lqm[idx]).abs() < 1e-4,
                        "TP1 ragged {label} rep={rep} lqm[{idx}] got={} exp={}",
                        got_lqm[idx],
                        exp_lqm[idx]
                    );
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "markov_graph_destroy",
            )
            .unwrap();
        }
    }

    // Case 3: Generic `markov_rank != 256` fallback (`markov_rank = 96`, B=2).
    {
        let g_rank = 96usize;
        let g_vocab = 512usize;
        let g_reqs = 2usize;
        let g_spec = 4usize;
        let g_embed: Vec<bf16> = (0..g_vocab * g_rank)
            .map(|i| bf16::from_f32(((i % 29) as f32 - 14.0) * 0.03125))
            .collect();
        let g_head: Vec<bf16> = (0..g_vocab * g_rank)
            .map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.03125))
            .collect();
        let g_base: Vec<bf16> = (0..g_reqs * g_spec * g_vocab)
            .map(|i| {
                let row = i / g_vocab;
                let v = i % g_vocab;
                let peak = if v == (row * 67 + 19) % g_vocab { 6.0 } else { 0.0 };
                bf16::from_f32(peak + ((i % 17) as f32 - 8.0) * 0.0625)
            })
            .collect();
        let g_anchors = [7u32, 123u32];
        let d_ge = DevBuf::new(g_embed.len() * 2);
        let d_gh = DevBuf::new(g_head.len() * 2);
        let d_gb = DevBuf::new(g_base.len() * 2);
        let d_ga = DevBuf::new(g_anchors.len() * 4);
        let d_gt = DevBuf::new(g_reqs * g_spec * 4);
        let d_gl = DevBuf::new(g_reqs * g_spec * 4);
        d_ge.upload(&g_embed);
        d_gh.upload(&g_head);
        d_gb.upload(&g_base);
        d_ga.upload(&g_anchors);

        let args = MarkovWalkArgs {
            base_logits_bf16: d_gb.ptr,
            step0_bias_bf16: DevicePtr::NULL,
            anchor_tokens_dev: d_ga.ptr,
            markov_embed_bf16: d_ge.ptr,
            markov_head_weights: d_gh.ptr,
            markov_head_scales: DevicePtr::NULL,
            markov_head_int4: false,
            req_n_spec_dev: DevicePtr::NULL,
            req_row_offsets_dev: DevicePtr::NULL,
            out_tokens_dev: d_gt.ptr,
            out_log_q_max_dev: d_gl.ptr,
            num_reqs: g_reqs,
            max_n_spec: g_spec,
            markov_rank: g_rank,
            vocab_size: g_vocab,
            vocab_offset: 0,
            local_vocab: g_vocab,
            max_total_verify_rows: 24,
        };
        comm.markov_walk_greedy(stream.0, &args).unwrap();
        stream.sync();

        let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
            &g_base,
            None,
            &g_anchors,
            &g_embed,
            Some(&g_head),
            None,
            &[g_spec, g_spec],
            &[0, g_spec],
            g_reqs,
            g_spec,
            g_rank,
            g_vocab,
        );
        assert_eq!(d_gt.download::<u32>(g_reqs * g_spec), exp_tok);
        let got_lqm = d_gl.download::<f32>(g_reqs * g_spec);
        for i in 0..g_reqs * g_spec {
            assert!((got_lqm[i] - exp_lqm[i]).abs() < 1e-4);
        }
    }
}

#[test]
fn noop_markov_walk_int4_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping noop_markov_walk_int4_parity (no CUDA device)");
        return;
    }
    let comm = NoopComm;
    let stream = OwnedStream::new();
    let rank = 256usize;
    let vocab = 137usize;
    let max_spec = 6usize;

    let mut head_packed = vec![0u8; vocab * (rank / 2)];
    let mut head_scales = vec![0.0f32; vocab];
    let mut head_dq_bf16 = vec![bf16::ZERO; vocab * rank];
    for v in 0..vocab {
        let sc = 0.03125f32 * ((1 + (v % 4)) as f32);
        head_scales[v] = sc;
        for c in 0..rank {
            let q = (((v * 11 + c * 5) % 15) as i32) - 7;
            let dq = (q as f32) * sc;
            head_dq_bf16[v * rank + c] = bf16::from_f32(dq);
            let byte_idx = v * (rank / 2) + (c / 2);
            let nib = (q as i8 as u8) & 0x0f;
            if c % 2 == 0 {
                head_packed[byte_idx] |= nib;
            } else {
                head_packed[byte_idx] |= nib << 4;
            }
        }
    }
    let mut embed = vec![bf16::ZERO; vocab * rank];
    for (i, v) in embed.iter_mut().enumerate() {
        let val = (((i * 31) % 23) as f32 - 11.0) * 0.05;
        *v = bf16::from_f32(val);
    }

    let d_head = DevBuf::new(head_packed.len());
    d_head.upload(&head_packed);
    let d_scales = DevBuf::new(head_scales.len() * 4);
    d_scales.upload(&head_scales);
    let d_embed = DevBuf::new(embed.len() * 2);
    d_embed.upload(&embed);

    for &(num_reqs, ref n_specs) in &[(1usize, vec![6usize]), (4usize, vec![6usize, 4, 2, 5])] {
        let mut row_off = Vec::with_capacity(num_reqs);
        let mut total_rows = 0usize;
        for &k in n_specs {
            row_off.push(total_rows);
            total_rows += k;
        }
        let mut base = vec![bf16::ZERO; total_rows * vocab];
        for (i, v) in base.iter_mut().enumerate() {
            let val = (((i * 19) % 41) as f32 - 20.0) * 0.1;
            *v = bf16::from_f32(val);
        }
        let anchors: Vec<u32> = (0..num_reqs).map(|r| ((r * 29 + 5) % vocab) as u32).collect();

        let d_base = DevBuf::new(base.len() * 2);
        d_base.upload(&base);
        let d_anc = DevBuf::new(anchors.len() * 4);
        d_anc.upload(&anchors);
        let n_spec_i32: Vec<i32> = n_specs.iter().map(|&x| x as i32).collect();
        let row_off_i32: Vec<i32> = row_off.iter().map(|&x| x as i32).collect();
        let d_ns = DevBuf::new(n_spec_i32.len() * 4);
        d_ns.upload(&n_spec_i32);
        let d_ro = DevBuf::new(row_off_i32.len() * 4);
        d_ro.upload(&row_off_i32);
        let d_out_tok = DevBuf::new(num_reqs * max_spec * 4);
        let d_out_lqm = DevBuf::new(num_reqs * max_spec * 4);

        let args = MarkovWalkArgs {
            base_logits_bf16: d_base.ptr,
            step0_bias_bf16: DevicePtr::NULL,
            anchor_tokens_dev: d_anc.ptr,
            markov_embed_bf16: d_embed.ptr,
            markov_head_weights: d_head.ptr,
            markov_head_scales: d_scales.ptr,
            markov_head_int4: true,
            req_n_spec_dev: if num_reqs > 1 { d_ns.ptr } else { DevicePtr::NULL },
            req_row_offsets_dev: if num_reqs > 1 { d_ro.ptr } else { DevicePtr::NULL },
            out_tokens_dev: d_out_tok.ptr,
            out_log_q_max_dev: d_out_lqm.ptr,
            num_reqs,
            max_n_spec: max_spec,
            markov_rank: rank,
            vocab_size: vocab,
            vocab_offset: 0,
            local_vocab: vocab,
            max_total_verify_rows: 24,
        };
        comm.markov_walk_greedy(stream.0, &args).unwrap();
        stream.sync();

        let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
            &base,
            None,
            &anchors,
            &embed,
            Some(&head_dq_bf16),
            None,
            n_specs,
            &row_off,
            num_reqs,
            max_spec,
            rank,
            vocab,
        );
        assert_eq!(d_out_tok.download::<u32>(num_reqs * max_spec), exp_tok);
        let got_lqm = d_out_lqm.download::<f32>(num_reqs * max_spec);
        for i in 0..num_reqs * max_spec {
            assert!(
                (got_lqm[i] - exp_lqm[i]).abs() < 5e-4,
                "B={num_reqs} i={i}: got={} exp={}",
                got_lqm[i],
                exp_lqm[i]
            );
        }
    }
}

#[test]
fn noop_markov_walk_b1_fp8_parity() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 {
        eprintln!("skipping noop_markov_walk_b1_fp8_parity (no CUDA device)");
        return;
    }
    let comm = NoopComm;
    let stream = OwnedStream::new();
    let rank = 256usize;
    let vocab = 193usize;
    let max_spec = 7usize;

    let head_fp8: Vec<u8> = (0..vocab * rank)
        .map(|i| {
            let sign = if (i % 5) == 0 { 0x80 } else { 0x00 };
            let exp = ((i % 7) + 3) as u8;
            let mant = (i % 8) as u8;
            sign | (exp << 3) | mant
        })
        .collect();
    let head_scales: Vec<f32> = (0..vocab)
        .map(|v| 0.05f32 + ((v % 9) as f32) * 0.02f32)
        .collect();
    let embed: Vec<bf16> = (0..vocab * rank)
        .map(|i| bf16::from_f32((((i * 29) % 31) as f32 - 15.0) * 0.04))
        .collect();
    let base: Vec<bf16> = (0..max_spec * vocab)
        .map(|i| bf16::from_f32((((i * 17) % 43) as f32 - 21.0) * 0.09))
        .collect();
    let anchors = vec![17u32];

    let d_head = DevBuf::new(head_fp8.len());
    d_head.upload(&head_fp8);
    let d_scales = DevBuf::new(head_scales.len() * 4);
    d_scales.upload(&head_scales);
    let d_embed = DevBuf::new(embed.len() * 2);
    d_embed.upload(&embed);
    let d_base = DevBuf::new(base.len() * 2);
    d_base.upload(&base);
    let d_anc = DevBuf::new(4);
    d_anc.upload(&anchors);
    let d_out_tok = DevBuf::new(max_spec * 4);
    let d_out_lqm = DevBuf::new(max_spec * 4);

    let args = MarkovWalkArgs {
        base_logits_bf16: d_base.ptr,
        step0_bias_bf16: DevicePtr::NULL,
        anchor_tokens_dev: d_anc.ptr,
        markov_embed_bf16: d_embed.ptr,
        markov_head_weights: d_head.ptr,
        markov_head_scales: d_scales.ptr,
        markov_head_int4: false,
        req_n_spec_dev: DevicePtr::NULL,
        req_row_offsets_dev: DevicePtr::NULL,
        out_tokens_dev: d_out_tok.ptr,
        out_log_q_max_dev: d_out_lqm.ptr,
        num_reqs: 1,
        max_n_spec: max_spec,
        markov_rank: rank,
        vocab_size: vocab,
        vocab_offset: 0,
        local_vocab: vocab,
        max_total_verify_rows: 24,
    };
    comm.markov_walk_greedy(stream.0, &args).unwrap();
    stream.sync();

    let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
        &base,
        None,
        &anchors,
        &embed,
        None,
        Some((&head_fp8, &head_scales)),
        &[max_spec],
        &[0],
        1,
        max_spec,
        rank,
        vocab,
    );
    assert_eq!(d_out_tok.download::<u32>(max_spec), exp_tok);
    let got_lqm = d_out_lqm.download::<f32>(max_spec);
    for i in 0..max_spec {
        assert!(
            (got_lqm[i] - exp_lqm[i]).abs() < 5e-4,
            "B=1 FP8 ping-pong i={i}: got={} exp={}",
            got_lqm[i],
            exp_lqm[i]
        );
    }
}

#[test]
fn roce_tp2_markov_walk_loopback_parity_and_graph_replay() {
    if dsv4_cuda::device_count().unwrap_or(0) <= 0 || discover_hcas(&[]).is_err() {
        eprintln!("skipping roce_tp2_markov_walk_loopback_parity_and_graph_replay (no CUDA device / RoCE HCA)");
        return;
    }
    let _guard = LOOPBACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("DSV4_MARKOV_LOOPBACK", "1");
    let addr = free_loopback_addr();
    let hcas = discover_hcas(&[]).expect("need active RoCE HCAs on Spark");
    let gid = select_roce_v2_gid(&hcas, None).unwrap();
    let barrier = Arc::new(Barrier::new(2));

    let vocab = 4096usize;
    let local_vocab = vocab / 2;
    let rank_dim = 256usize;
    let max_n_spec = 5usize;

    let embed: Arc<Vec<bf16>> = Arc::new(
        (0..vocab * rank_dim)
            .map(|i| {
                let v = (((i.wrapping_mul(41) ^ (i >> 4)) % 97) as f32 - 48.0) * 0.015625;
                bf16::from_f32(v)
            })
            .collect(),
    );
    let head_bf16: Arc<Vec<bf16>> = Arc::new(
        (0..vocab * rank_dim)
            .map(|i| {
                let v = (((i.wrapping_mul(67) ^ (i >> 5)) % 89) as f32 - 44.0) * 0.015625;
                bf16::from_f32(v)
            })
            .collect(),
    );
    let head_fp8: Arc<Vec<u8>> = Arc::new(
        (0..vocab * rank_dim)
            .map(|i| {
                let sign = ((i.wrapping_mul(19) >> 3) & 1) as u8;
                let exp = (2 + (i.wrapping_mul(31) % 8)) as u8;
                let mant = (i.wrapping_mul(11) & 7) as u8;
                (sign << 7) | (exp << 3) | mant
            })
            .collect(),
    );
    let head_scales: Arc<Vec<f32>> = Arc::new(
        (0..vocab)
            .map(|v| 0.04 + ((v % 23) as f32) * 0.004)
            .collect(),
    );

    let mut handles = Vec::new();
    for rank in 0..2usize {
        let addr_c = addr.clone();
        let hcas_c = hcas.clone();
        let barrier_c = Arc::clone(&barrier);
        let embed_c = Arc::clone(&embed);
        let head_bf16_c = Arc::clone(&head_bf16);
        let head_fp8_c = Arc::clone(&head_fp8);
        let head_scales_c = Arc::clone(&head_scales);

        handles.push(thread::spawn(move || {
            let mut cfg = RoceConfig::new(2, rank, addr_c);
            cfg.hca_names = hcas_c;
            cfg.gid_index = Some(gid);
            cfg.max_bytes = 64 * 1024;
            cfg.max_gather_bytes = 64 * 1024;
            cfg.spin_limit = 20_000_000;
            let allowed: Vec<usize> = allowed_cpus().unwrap().into_iter().collect();
            cfg.proxy_cpu_core = Some(allowed[allowed.len().saturating_sub(1 + rank)]);

            let comm = RoceOneshotComm::new(&cfg).expect("RoceOneshotComm markov init");
            assert!(comm.supports_markov_walk_greedy());
            let stream = OwnedStream::new();
            let vocab_offset = rank * local_vocab;

            let d_embed = DevBuf::new(embed_c.len() * 2);
            d_embed.upload(&embed_c);
            let head_bf16_shard =
                &head_bf16_c[vocab_offset * rank_dim..(vocab_offset + local_vocab) * rank_dim];
            let d_head_bf16 = DevBuf::new(head_bf16_shard.len() * 2);
            d_head_bf16.upload(head_bf16_shard);
            let head_fp8_shard =
                &head_fp8_c[vocab_offset * rank_dim..(vocab_offset + local_vocab) * rank_dim];
            let d_head_fp8 = DevBuf::new(head_fp8_shard.len());
            d_head_fp8.upload(head_fp8_shard);
            let head_scales_shard = &head_scales_c[vocab_offset..vocab_offset + local_vocab];
            let d_head_scales = DevBuf::new(head_scales_shard.len() * 4);
            d_head_scales.upload(head_scales_shard);

            // Subtest A: B=1, BF16 exact with precomputed `step0_bias` (peaks span both ranks!).
            let base_full_a: Vec<bf16> = (0..max_n_spec * vocab)
                .map(|i| {
                    let step = i / vocab;
                    let v = i % vocab;
                    // Alternate winning shard: step 0 -> rank1, step 1 -> rank0, step 2 -> rank1, ...
                    let winner = if step % 2 == 0 {
                        local_vocab + 137 + step * 73
                    } else {
                        211 + step * 91
                    };
                    let peak = if v == winner { 8.0 } else { 0.0 };
                    bf16::from_f32(peak + ((i % 37) as f32 - 18.0) * 0.0625)
                })
                .collect();
            let s0_full_a: Vec<bf16> = (0..vocab)
                .map(|v| {
                    let bonus = if v == local_vocab + 555 { 9.5 } else { 0.0 };
                    bf16::from_f32(bonus + ((v % 19) as f32 - 9.0) * 0.03125)
                })
                .collect();
            let mut base_shard_a = Vec::with_capacity(max_n_spec * local_vocab);
            for s in 0..max_n_spec {
                base_shard_a.extend_from_slice(
                    &base_full_a[s * vocab + vocab_offset..s * vocab + vocab_offset + local_vocab],
                );
            }
            let s0_shard_a = &s0_full_a[vocab_offset..vocab_offset + local_vocab];
            let d_base_a = DevBuf::new(base_shard_a.len() * 2);
            let d_s0_a = DevBuf::new(s0_shard_a.len() * 2);
            let d_tok_a = DevBuf::new(max_n_spec * 4);
            let d_lqm_a = DevBuf::new(max_n_spec * 4);
            d_base_a.upload(&base_shard_a);
            d_s0_a.upload(s0_shard_a);

            let args_a = MarkovWalkArgs {
                base_logits_bf16: d_base_a.ptr,
                step0_bias_bf16: d_s0_a.ptr,
                anchor_tokens_dev: DevicePtr::NULL,
                markov_embed_bf16: d_embed.ptr,
                markov_head_weights: d_head_bf16.ptr,
                markov_head_scales: DevicePtr::NULL,
                markov_head_int4: false,
                req_n_spec_dev: DevicePtr::NULL,
                req_row_offsets_dev: DevicePtr::NULL,
                out_tokens_dev: d_tok_a.ptr,
                out_log_q_max_dev: d_lqm_a.ptr,
                num_reqs: 1,
                max_n_spec,
                markov_rank: rank_dim,
                vocab_size: vocab,
                vocab_offset,
                local_vocab,
                max_total_verify_rows: 24,
            };
            barrier_c.wait();
            comm.markov_walk_greedy(stream.0, &args_a).unwrap();
            stream.sync();
            comm.check_health().unwrap();

            let (exp_tok_a, exp_lqm_a) = cpu_reference_markov_walk(
                &base_full_a,
                Some(&s0_full_a),
                &[0u32],
                &embed_c,
                Some(&head_bf16_c),
                None,
                &[max_n_spec],
                &[0],
                1,
                max_n_spec,
                rank_dim,
                vocab,
            );
            assert_eq!(
                d_tok_a.download::<u32>(max_n_spec),
                exp_tok_a,
                "TP2 rank {rank} Subtest A BF16 tokens mismatch"
            );
            let got_lqm_a = d_lqm_a.download::<f32>(max_n_spec);
            for i in 0..max_n_spec {
                assert!(
                    (got_lqm_a[i] - exp_lqm_a[i]).abs() < 1e-4,
                    "TP2 rank {rank} Subtest A lqm[{i}] got={} exp={}",
                    got_lqm_a[i],
                    exp_lqm_a[i]
                );
            }

            // Subtest B + C: Ragged B=6 EdgeAgent (`[5, 3, 1, 4, 2, 5]`), FP8 Stage-B,
            // captured in a CUDA Graph and replayed 3x advancing device `epoch` by 15 ops!
            let num_reqs = 6usize;
            let req_n_spec = [5usize, 3, 1, 4, 2, 5];
            let req_n_spec_i32: Vec<i32> = req_n_spec.iter().map(|&x| x as i32).collect();
            let mut req_row_offsets = Vec::with_capacity(num_reqs);
            let mut total_rows = 0usize;
            for &k in &req_n_spec {
                req_row_offsets.push(total_rows);
                total_rows += k;
            }
            let req_row_offsets_i32: Vec<i32> = req_row_offsets.iter().map(|&x| x as i32).collect();

            let d_nspec = DevBuf::new(num_reqs * 4);
            let d_roffs = DevBuf::new(num_reqs * 4);
            let d_anchors = DevBuf::new(num_reqs * 4);
            let d_base_b = DevBuf::new(total_rows * local_vocab * 2);
            let d_tok_b = DevBuf::new(num_reqs * max_n_spec * 4);
            let d_lqm_b = DevBuf::new(num_reqs * max_n_spec * 4);
            d_nspec.upload(&req_n_spec_i32);
            d_roffs.upload(&req_row_offsets_i32);

            let args_b = MarkovWalkArgs {
                base_logits_bf16: d_base_b.ptr,
                step0_bias_bf16: DevicePtr::NULL,
                anchor_tokens_dev: d_anchors.ptr,
                markov_embed_bf16: d_embed.ptr,
                markov_head_weights: d_head_fp8.ptr,
                markov_head_scales: d_head_scales.ptr,
                markov_head_int4: false,
                req_n_spec_dev: d_nspec.ptr,
                req_row_offsets_dev: d_roffs.ptr,
                out_tokens_dev: d_tok_b.ptr,
                out_log_q_max_dev: d_lqm_b.ptr,
                num_reqs,
                max_n_spec,
                markov_rank: rank_dim,
                vocab_size: vocab,
                vocab_offset,
                local_vocab,
                max_total_verify_rows: 24,
            };

            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_begin_capture(stream.0 .0) },
                "tp2_markov_graph_begin",
            )
            .unwrap();
            comm.markov_walk_greedy(stream.0, &args_b).unwrap();
            let mut g_exec = 0u64;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_stream_end_capture_instantiate(stream.0 .0, &mut g_exec)
                },
                "tp2_markov_graph_end",
            )
            .unwrap();

            for rep in 0..3usize {
                let anchors: Vec<u32> = (0..num_reqs)
                    .map(|r| ((r * 389 + rep * 173 + 29) % vocab) as u32)
                    .collect();
                let base_full: Vec<bf16> = (0..total_rows * vocab)
                    .map(|i| {
                        let row = i / vocab;
                        let v = i % vocab;
                        let winner = if (row + rep) % 2 == 0 {
                            local_vocab + ((row * 97 + rep * 53 + 17) % local_vocab)
                        } else {
                            (row * 131 + rep * 61 + 23) % local_vocab
                        };
                        let peak = if v == winner { 8.5 } else { 0.0 };
                        bf16::from_f32(peak + (((i + rep * 5) % 29) as f32 - 14.0) * 0.0625)
                    })
                    .collect();
                let mut base_shard = Vec::with_capacity(total_rows * local_vocab);
                for row in 0..total_rows {
                    base_shard.extend_from_slice(
                        &base_full[row * vocab + vocab_offset
                            ..row * vocab + vocab_offset + local_vocab],
                    );
                }
                d_anchors.upload(&anchors);
                d_base_b.upload(&base_shard);

                barrier_c.wait();
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_graph_launch(g_exec, stream.0 .0) },
                    "tp2_markov_graph_launch",
                )
                .unwrap();
                stream.sync();
                comm.check_health().unwrap();

                let (exp_tok, exp_lqm) = cpu_reference_markov_walk(
                    &base_full,
                    None,
                    &anchors,
                    &embed_c,
                    None,
                    Some((&head_fp8_c, &head_scales_c)),
                    &req_n_spec,
                    &req_row_offsets,
                    num_reqs,
                    max_n_spec,
                    rank_dim,
                    vocab,
                );
                assert_eq!(
                    d_tok_b.download::<u32>(num_reqs * max_n_spec),
                    exp_tok,
                    "TP2 rank {rank} ragged FP8 graph rep={rep} tokens mismatch"
                );
                let got_lqm = d_lqm_b.download::<f32>(num_reqs * max_n_spec);
                for i in 0..num_reqs * max_n_spec {
                    assert!(
                        (got_lqm[i] - exp_lqm[i]).abs() < 1e-4,
                        "TP2 rank {rank} ragged FP8 graph rep={rep} lqm[{i}] got={} exp={}",
                        got_lqm[i],
                        exp_lqm[i]
                    );
                }
            }
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_graph_destroy(g_exec) },
                "tp2_markov_graph_destroy",
            )
            .unwrap();

            // Verify seamless epoch interoperability with standalone `all_reduce_inplace` after graph replays.
            let d_ar = DevBuf::new(64);
            let ar_vals: Vec<f32> = (0..16)
                .map(|i| (rank as f32 + 1.0) * (i as f32 + 2.0))
                .collect();
            d_ar.upload(&ar_vals);
            barrier_c.wait();
            comm.all_reduce_inplace(stream.0, d_ar.ptr, 16, DType::F32)
                .unwrap();
            stream.sync();
            comm.check_health().unwrap();
            let ar_out = d_ar.download::<f32>(16);
            for i in 0..16 {
                assert!((ar_out[i] - 3.0 * (i as f32 + 2.0)).abs() < 1e-5);
            }

            // Exact proxy op count: 5 (Subtest A) + 3 * 5 (Graph replays) + 1 (post AR) = 21 ops.
            barrier_c.wait();
            for _ in 0..200 {
                if comm.stats().last_seq >= 21 {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(comm.stats().ops_posted, 21);
        }));
    }

    for h in handles {
        h.join().expect("RoCE TP2 Markov walk loopback rank panicked");
    }
}

