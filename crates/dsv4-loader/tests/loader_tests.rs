// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{BitRate, Codebook, DType, EngineError, Exl3MoePlan, ExpertBits, LayerPlan};
use dsv4_loader::{
    dequant_mxfp8_row_to_f32, expand_and_swizzle_mxfp8_2d_scales_to_128x4, f32_to_fp8_e4m3fn,
    fp8_e4m3fn_to_f32, load_and_validate_exl3_plan, parse_dsv4_completion,
    parse_extended_config_str, parse_safetensors_header,
    quantize_bf16_rows_to_fp8_e4m3fn, quantize_bf16_rows_to_int4_sym, read_tensor_bytes_from_file,
    render_dsv4_chat_prompt, render_dsv4_chat_prompt_from_json, swizzle_mxfp8_scales_1d_to_128x4,
    unswizzle_mxfp8_128x4_scales, ChatFormatOptions, ChatTokenizer, CheckpointIndex, ConfFeatHead,
    DirectReadFile, DoubleBufferedDirectReader, Dsv4ChatTokenizer, FileWeightLoader, Mxfp8ShardMode,
    ReasoningEffort, WeightLoader, WfmtOverlay, ASSISTANT_SP_TOKEN, BLACKWELL_SF_TILE_K,
    BLACKWELL_SF_TILE_M, BOS_TOKEN, DEFAULT_DOUBLE_BUFFER_BYTES, DIRECT_ALIGN, EOS_TOKEN,
    REASONING_EFFORT_HIGH, REASONING_EFFORT_MAX, SYSTEM_SP_TOKEN, THINKING_END_TOKEN,
    THINKING_START_TOKEN, USER_SP_TOKEN,
};
use half::bf16;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dsv4_loader_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut header_obj = Map::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len();
        header_obj.insert(
            name.to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        payload.extend_from_slice(bytes);
        offset = end;
    }
    header_obj.insert("__metadata__".to_owned(), json!({"format": "pt"}));
    let header_bytes = serde_json::to_vec(&Value::Object(header_obj)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    f.write_all(&payload).unwrap();
    f.flush().unwrap();
}

#[test]
fn safetensors_index_roundtrip_and_corruption_checks() {
    let tmp = TempDir::new("st_roundtrip");
    let shard0 = tmp.path().join("model-00001-of-00002.safetensors");
    let shard1 = tmp.path().join("model-00002-of-00002.safetensors");

    let f32_vals: Vec<f32> = vec![1.25, -2.5, 3.75, 4.0];
    let bf16_vals: Vec<u16> = vec![
        bf16::from_f32(0.5).to_bits(),
        bf16::from_f32(-1.0).to_bits(),
        bf16::from_f32(2.0).to_bits(),
        bf16::from_f32(3.5).to_bits(),
    ];
    let fp8_vals: Vec<u8> = (0u8..64).collect();
    let scale_vals: Vec<u8> = vec![127, 128];

    write_safetensors_file(
        &shard0,
        &[
            ("norm.weight", "BF16", &[4], bytemuck::cast_slice(&bf16_vals)),
            ("layers.0.attn.attn_sink", "F32", &[4], bytemuck::cast_slice(&f32_vals)),
        ],
    );
    write_safetensors_file(
        &shard1,
        &[
            ("proj.weight", "F8_E4M3", &[2, 32], &fp8_vals),
            ("proj.scale", "F8_E8M0", &[2, 1], &scale_vals),
        ],
    );

    let index_json = json!({
        "metadata": {"total_size": 100},
        "weight_map": {
            "norm.weight": "model-00001-of-00002.safetensors",
            "layers.0.attn.attn_sink": "model-00001-of-00002.safetensors",
            "proj.weight": "model-00002-of-00002.safetensors",
            "proj.scale": "model-00002-of-00002.safetensors",
        }
    });
    fs::write(
        tmp.path().join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json).unwrap(),
    )
    .unwrap();

    let idx = CheckpointIndex::open(tmp.path()).unwrap();
    let loc_sink = idx.locate_tensor("layers.0.attn.attn_sink").unwrap();
    assert_eq!(loc_sink.dtype, DType::F32);
    assert_eq!(loc_sink.shape, vec![4]);
    assert_eq!(loc_sink.byte_len, 16);

    let loader = FileWeightLoader::new(1, 0).unwrap();
    let sink = loader.load_tensor(&idx, "layers.0.attn.attn_sink").unwrap();
    assert_eq!(sink.as_f32_slice().unwrap(), &f32_vals[..]);

    let norm = loader.load_tensor(&idx, "norm.weight").unwrap();
    assert_eq!(norm.as_u16_slice().unwrap(), &bf16_vals[..]);

    let loc_proj = idx.locate_tensor("proj.weight").unwrap();
    let raw_proj = read_tensor_bytes_from_file(&loc_proj.file, &loc_proj).unwrap();
    assert_eq!(raw_proj, fp8_vals);

    // Corrupt header length -> parse_safetensors_header must fail loudly.
    let bad = tmp.path().join("bad.safetensors");
    fs::write(&bad, 999_999u64.to_le_bytes()).unwrap();
    assert!(parse_safetensors_header(&bad).is_err());
}

#[test]
fn safetensors_open_rejects_truncated_and_missing_while_open_allowing_partial_skips() {
    let tmp = TempDir::new("st_partial");
    let shard0 = tmp.path().join("model-00001-of-00003.safetensors");
    let shard1 = tmp.path().join("model-00002-of-00003.safetensors");
    let shard2_missing = tmp.path().join("model-00003-of-00003.safetensors");

    let vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    write_safetensors_file(&shard0, &[("a.weight", "F32", &[4], bytemuck::cast_slice(&vals))]);
    write_safetensors_file(&shard1, &[("b.weight", "F32", &[4], bytemuck::cast_slice(&vals))]);
    write_safetensors_file(
        &shard2_missing,
        &[("c.weight", "F32", &[4], bytemuck::cast_slice(&vals))],
    );

    let index_json = json!({
        "weight_map": {
            "a.weight": "model-00001-of-00003.safetensors",
            "b.weight": "model-00002-of-00003.safetensors",
            "c.weight": "model-00003-of-00003.safetensors",
        }
    });
    fs::write(
        tmp.path().join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json).unwrap(),
    )
    .unwrap();

    // Baseline: all 3 shards healthy -> strict `open()` succeeds.
    assert!(CheckpointIndex::open(tmp.path()).is_ok());

    // Truncate shard1 by 4 bytes -> strict `open()` must fail loudly.
    let bytes1 = fs::read(&shard1).unwrap();
    fs::write(&shard1, &bytes1[..bytes1.len() - 4]).unwrap();
    assert!(CheckpointIndex::open(tmp.path()).is_err());

    // Delete shard2 completely and restore shard1 -> strict `open()` must still fail loudly.
    fs::write(&shard1, &bytes1).unwrap();
    fs::remove_file(&shard2_missing).unwrap();
    assert!(CheckpointIndex::open(tmp.path()).is_err());

    // Re-truncate shard1 and open with explicit `open_allowing_partial()`.
    fs::write(&shard1, &bytes1[..bytes1.len() - 4]).unwrap();
    let idx = CheckpointIndex::open_allowing_partial(tmp.path()).unwrap();
    assert!(idx.is_tensor_available("a.weight"));
    assert!(!idx.is_tensor_available("b.weight"));
    assert!(!idx.is_tensor_available("c.weight"));
    assert_eq!(
        idx.skipped_shard_names(),
        vec![
            "model-00002-of-00003.safetensors".to_owned(),
            "model-00003-of-00003.safetensors".to_owned(),
        ]
    );

    let loader = FileWeightLoader::new(1, 0).unwrap();
    assert_eq!(loader.load_tensor(&idx, "a.weight").unwrap().as_f32_slice().unwrap(), &vals[..]);
    assert!(loader.load_tensor(&idx, "b.weight").is_err());
    assert!(loader.load_tensor(&idx, "c.weight").is_err());
}

#[test]
fn nested_hf_dsv4_config_parsing_and_quantize_config_synthesis() {
    let tmp = TempDir::new("hf_dsv4_config");
    let nested_cfg = r#"{
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "image_token_id": 129264,
        "quantization_config": {
            "quant_method": "exl3"
        },
        "text_config": {
            "model_type": "deepseek_v4",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 4,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 1048576,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "compress_ratios": [0, 0, 4, 128],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [1, 2, 3],
            "dspark_markov_rank": 256
        }
    }"#;
    fs::write(tmp.path().join("config.json"), nested_cfg).unwrap();

    let quantize_cfg = r#"{
        "quant_method": "exl3",
        "codebook": "mcg",
        "bits": 2.0,
        "tensor_storage": {
            "model.layers.0.mlp.experts.0.gate_proj": {"bits_per_weight": 3.0},
            "model.layers.0.mlp.experts.0.down_proj": {"bits_per_weight": 2.0},
            "mtp.0.mlp.experts.1.gate_proj": {"bits_per_weight": 3.0}
        }
    }"#;
    fs::write(tmp.path().join("quantize_config.json"), quantize_cfg).unwrap();

    let loader = FileWeightLoader::new(2, 0).unwrap();
    let cfg = loader.load_config(tmp.path()).unwrap();
    assert_eq!(cfg.num_hidden_layers, 4);
    assert_eq!(cfg.hidden_size, 5120);
    assert_eq!(cfg.hc_post_alpha, 2.0);
    assert_eq!(cfg.image_token_id, 129_264);
    assert_eq!(cfg.kv_source_layer_ids, vec![2, 3]);
    assert_eq!(cfg.index_source_layer_ids, vec![2]);
    assert_eq!(cfg.dspark_n_routed_experts, 4);
    assert_eq!(cfg.dspark_num_experts_per_tok, 2);

    let ext = loader.load_extended_config(tmp.path()).unwrap();
    assert_eq!(ext.pad_token_id, ext.eos_token_id);
    assert_eq!(ext.dspark_target_layer_ids, vec![1, 2, 3]);
    assert_eq!(ext.dspark_markov_rank, 256);

    let plan = load_and_validate_exl3_plan(tmp.path(), &cfg).unwrap();
    assert_eq!(plan.codebook, Codebook::Mcg);
    assert_eq!(plan.num_layers, 4);
    assert_eq!(plan.num_experts, 4);
    assert_eq!(plan.drafter_num_experts, 4);
    assert!(plan.layer(4).is_some());
    assert_eq!(plan.layer(0).unwrap().bits[0].k_gu.integer_k(), Some(3));
    assert_eq!(plan.layer(0).unwrap().bits[0].k_d.integer_k(), Some(2));
}

#[test]
fn tp_sharded_exl3_moe_bank_fp8_wfmt_and_mxfp8() {
    let tmp = TempDir::new("exl3_tp2");
    let hidden = 256usize;
    let inter_full = 256usize; // TP=2 -> 128 local (128-aligned Hadamard block)
    let inter_local = 128usize;

    let k2 = BitRate::from_half_steps(4).unwrap();
    let k3 = BitRate::from_half_steps(6).unwrap();
    let k4 = BitRate::from_half_steps(8).unwrap();
    let k5 = BitRate::from_half_steps(10).unwrap();

    let mut layers = BTreeMap::new();
    layers.insert(
        0,
        LayerPlan::build(
            0,
            vec![
                ExpertBits { k_gu: k4, k_d: k4 },
                ExpertBits { k_gu: k2, k_d: k2 },
                ExpertBits { k_gu: k5, k_d: k5 },
                ExpertBits { k_gu: k3, k_d: k3 },
            ],
        ),
    );
    let plan = Exl3MoePlan {
        num_layers: 1,
        num_experts: 4,
        hidden_size: hidden,
        moe_intermediate_size: inter_full,
        codebook: Codebook::Mcg,
        base_model: None,
        layers,
        drafter_num_experts: 0,
        drafter_layers: BTreeMap::new(),
    };

    let mut owned_bytes: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mcg_bytes = (Codebook::Mcg.marker() as i32).to_le_bytes().to_vec();

    // Generate distinct deterministic values for every routed expert (e=0..4).
    let expert_ks: [usize; 4] = [4, 2, 5, 3];
    for (e, &k) in expert_ks.iter().enumerate() {
        let base = format!("model.layers.0.mlp.experts.{e}");
        for (proj, rows, cols) in [
            ("gate_proj", hidden, inter_full),
            ("up_proj", hidden, inter_full),
            ("down_proj", inter_full, hidden),
        ] {
            let r_tiles = rows / 16;
            let c_tiles = cols / 16;
            let wpt = 16 * k;
            let trellis: Vec<i16> = (0..r_tiles * c_tiles * wpt)
                .map(|idx| (((e + 1) * 1000 + idx) & 0x7FFF) as i16)
                .collect();
            let suh: Vec<u16> = (0..rows).map(|i| (0x3C00 + e * 10 + i) as u16).collect();
            let svh: Vec<u16> = (0..cols).map(|i| (0x4000 + e * 10 + i) as u16).collect();

            owned_bytes.push((
                format!("{base}.{proj}.trellis"),
                "I16",
                vec![r_tiles, c_tiles, wpt],
                bytemuck::cast_slice(&trellis).to_vec(),
            ));
            owned_bytes.push((
                format!("{base}.{proj}.suh"),
                "F16",
                vec![rows],
                bytemuck::cast_slice(&suh).to_vec(),
            ));
            owned_bytes.push((
                format!("{base}.{proj}.svh"),
                "F16",
                vec![cols],
                bytemuck::cast_slice(&svh).to_vec(),
            ));
            owned_bytes.push((format!("{base}.{proj}.mcg"), "I32", vec![], mcg_bytes.clone()));
        }
    }

    // Add FP8-128 dense projection for ColumnParallel + RowParallel sharding tests.
    let fp8_w: Vec<u8> = (0..256 * 256).map(|i| ((i * 7) % 120) as u8).collect();
    let fp8_s: Vec<u8> = vec![127, 128, 129, 130];
    owned_bytes.push((
        "model.layers.0.self_attn.q_b_proj.weight".to_owned(),
        "F8_E4M3",
        vec![256, 256],
        fp8_w.clone(),
    ));
    owned_bytes.push((
        "model.layers.0.self_attn.q_b_proj.weight_scale_inv".to_owned(),
        "F8_E8M0",
        vec![2, 2],
        fp8_s.clone(),
    ));

    // Add MXFP8 tensor for ColumnParallel sharding tests.
    let mxfp8_w: Vec<u8> = (0..64 * 128).map(|i| (i % 127) as u8).collect();
    let mxfp8_s: Vec<u8> = (0..2 * 4).map(|i| 120 + i as u8).collect();
    owned_bytes.push((
        "model.layers.2.self_attn.wq_b.weight".to_owned(),
        "F8_E4M3",
        vec![64, 128],
        mxfp8_w.clone(),
    ));
    owned_bytes.push((
        "model.layers.2.self_attn.wq_b.scale".to_owned(),
        "F8_E8M0",
        vec![2, 4],
        mxfp8_s.clone(),
    ));

    let shard_path = tmp.path().join("model.safetensors");
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned_bytes
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_file(&shard_path, &refs);

    // Also test WfmtOverlay (`wfmt.json` + `wfmt-e2m3rel32.safetensors`).
    let wfmt_dir = tmp.path().join("fp6");
    fs::create_dir_all(&wfmt_dir).unwrap();
    let wfmt_codes = vec![0x55u8; 256 * (256 * 3 / 4)];
    let wfmt_shift = vec![1u8; 256 * (256 / 32)];
    write_safetensors_file(
        &wfmt_dir.join("wfmt-e2m3rel32.safetensors"),
        &[
            (
                "model.layers.0.self_attn.q_b_proj.weight.e2m3rel32.codes",
                "U8",
                &[256, 192],
                &wfmt_codes,
            ),
            (
                "model.layers.0.self_attn.q_b_proj.weight.e2m3rel32.shift",
                "I8",
                &[256, 8],
                &wfmt_shift,
            ),
        ],
    );
    fs::write(
        wfmt_dir.join("wfmt.json"),
        serde_json::to_vec(&json!({
            "quantization_config": {
                "weight_formats": {
                    "model.layers.0.self_attn.q_b_proj.weight": "e2m3rel32"
                }
            },
            "data": {"file": "wfmt-e2m3rel32.safetensors"}
        }))
        .unwrap(),
    )
    .unwrap();

    let idx = CheckpointIndex::open(tmp.path()).unwrap();
    let overlay = WfmtOverlay::open(&wfmt_dir).unwrap();
    assert!(overlay.has_e2m3("model.layers.0.self_attn.q_b_proj.weight"));

    let full_loader = FileWeightLoader::new(1, 0).unwrap();
    let loader0 = FileWeightLoader::new(2, 0).unwrap();
    let loader1 = FileWeightLoader::new(2, 1).unwrap();

    let bank0 = loader0
        .load_routed_moe_bank(&idx, &plan, 0, "model.layers.0.mlp.experts", None)
        .unwrap();
    let bank1 = loader1
        .load_routed_moe_bank(&idx, &plan, 0, "model.layers.0.mlp.experts", None)
        .unwrap();

    assert_eq!(bank0.total_slots(), 4);
    assert_eq!(bank0.k_gu, vec![2, 3, 4, 5]);
    assert_eq!(bank0.k_d, vec![2, 3, 4, 5]);
    assert_eq!(bank0.inv_perm, vec![1, 3, 0, 2]);
    assert_eq!(bank0.perm, vec![2, 0, 3, 1]);

    // Verify 256-byte alignment of every expert slot offset.
    for p in 0..4 {
        assert_eq!(bank0.off_w1_bytes[p] % 256, 0);
        assert_eq!(bank0.off_w3_bytes[p] % 256, 0);
        assert_eq!(bank0.off_w2_bytes[p] % 256, 0);
    }

    // Reconstruct every expert's w1 and w2 trellis across TP=2 and verify bit-exact parity.
    for p in 0..4 {
        let e = bank0.inv_perm[p];
        let k = bank0.k_gu[p] as usize;
        let full_w1 = full_loader
            .load_tensor(&idx, &format!("model.layers.0.mlp.experts.{e}.gate_proj.trellis"))
            .unwrap();
        let full_w1_i16 = full_w1.as_i16_slice().unwrap();
        let r_tiles = hidden / 16;
        let c_full = inter_full / 16;
        let c_loc = inter_local / 16;
        let wpt = 16 * k;
        let off0 = (bank0.off_w1_bytes[p] / 2) as usize;
        let off1 = (bank1.off_w1_bytes[p] / 2) as usize;
        for rt in 0..r_tiles {
            let full_row = &full_w1_i16[rt * c_full * wpt..(rt + 1) * c_full * wpt];
            let s0 = &bank0.w13_trellis[off0 + rt * c_loc * wpt..off0 + (rt + 1) * c_loc * wpt];
            let s1 = &bank1.w13_trellis[off1 + rt * c_loc * wpt..off1 + (rt + 1) * c_loc * wpt];
            assert_eq!(&full_row[..c_loc * wpt], s0);
            assert_eq!(&full_row[c_loc * wpt..], s1);
        }

        let full_w2 = full_loader
            .load_tensor(&idx, &format!("model.layers.0.mlp.experts.{e}.down_proj.trellis"))
            .unwrap();
        let full_w2_i16 = full_w2.as_i16_slice().unwrap();
        let w2_loc_words = (inter_local / 16) * (hidden / 16) * wpt;
        let o2_0 = (bank0.off_w2_bytes[p] / 2) as usize;
        let o2_1 = (bank1.off_w2_bytes[p] / 2) as usize;
        assert_eq!(
            &full_w2_i16[..w2_loc_words],
            &bank0.w2_trellis[o2_0..o2_0 + w2_loc_words]
        );
        assert_eq!(
            &full_w2_i16[w2_loc_words..],
            &bank1.w2_trellis[o2_1..o2_1 + w2_loc_words]
        );
    }

    // Verify invalid TP=4 alignment (256/4 = 64, not 128-aligned) fails loudly.
    let bad_tp = FileWeightLoader::new(4, 0).unwrap();
    assert!(bad_tp
        .load_routed_moe_bank(&idx, &plan, 0, "model.layers.0.mlp.experts", None)
        .is_err());

    // Verify half-integer routed expert bitrate is rejected loudly with EngineError::Plan.
    let k2_5 = BitRate::from_half_steps(5).unwrap();
    let mut half_layers = BTreeMap::new();
    half_layers.insert(
        0,
        LayerPlan::build(
            0,
            vec![
                ExpertBits { k_gu: k4, k_d: k4 },
                ExpertBits { k_gu: k2_5, k_d: k2 },
                ExpertBits { k_gu: k5, k_d: k5 },
                ExpertBits { k_gu: k3, k_d: k3 },
            ],
        ),
    );
    let half_plan = Exl3MoePlan {
        layers: half_layers,
        ..plan.clone()
    };
    let err_routed = loader0
        .load_routed_moe_bank(&idx, &half_plan, 0, "model.layers.0.mlp.experts", None)
        .unwrap_err();
    assert!(
        matches!(err_routed, EngineError::Plan(_)),
        "expected EngineError::Plan for half-integer routed bitrate, got {err_routed:?}"
    );

    // Verify FP8-128 ColumnParallel sharding and WfmtE2m3 loading.
    let fp8_r0 = loader0
        .load_fp8_block128(
            &idx,
            "model.layers.0.self_attn.q_b_proj",
            Mxfp8ShardMode::ColumnParallel,
        )
        .unwrap();
    assert_eq!(fp8_r0.weight.shape, vec![128, 256]);
    assert_eq!(fp8_r0.scale.shape, vec![1, 2]);
    assert_eq!(fp8_r0.wgemm_fp8.len(), (128 / 8) * (256 / 256) * 2048);

    let wfmt_r0 = loader0
        .load_wfmt_e2m3(
            &idx,
            &overlay,
            "model.layers.0.self_attn.q_b_proj",
            Mxfp8ShardMode::ColumnParallel,
        )
        .unwrap();
    assert_eq!((wfmt_r0.out_features, wfmt_r0.in_features), (128, 256));
    assert_eq!(wfmt_r0.wgemm_codes.len(), (128 / 8) * (256 / 256) * 1536);
    assert_eq!(wfmt_r0.wgemm_shifts.len(), (128 / 8) * (256 / 256) * 64);

    // Verify MXFP8 ColumnParallel sharding across TP=2 reconstructs full weight & scale.
    let mx0 = loader0
        .load_mxfp8(
            &idx,
            "model.layers.2.self_attn.wq_b",
            Mxfp8ShardMode::ColumnParallel,
        )
        .unwrap();
    let mx1 = loader1
        .load_mxfp8(
            &idx,
            "model.layers.2.self_attn.wq_b",
            Mxfp8ShardMode::ColumnParallel,
        )
        .unwrap();
    assert_eq!(mx0.weight.shape, vec![32, 128]);
    assert_eq!(mx0.scale.shape, vec![1, 4]);
    let mut joined_w = mx0.weight.data.clone();
    joined_w.extend_from_slice(&mx1.weight.data);
    assert_eq!(joined_w, mxfp8_w);
    let mut joined_s = mx0.scale.data.clone();
    joined_s.extend_from_slice(&mx1.scale.data);
    assert_eq!(joined_s, mxfp8_s);
}

#[test]
fn fp8_edge_cases_and_dequant_mxfp8() {
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(0.0)), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1.0)), 1.0);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-1.5)), -1.5);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(448.0)), 448.0);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1000.0)), 448.0);
    assert_eq!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(-1000.0)), -448.0);
    assert_eq!(
        fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(1.0 / 512.0)),
        1.0 / 512.0
    );
    assert!(fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(f32::NAN)).is_nan());

    let w = vec![f32_to_fp8_e4m3fn(2.0); 32];
    let s = vec![128u8]; // 2^1 = 2.0
    let dq = dequant_mxfp8_row_to_f32(&w, &s).unwrap();
    assert!(dq.iter().all(|&x| (x - 4.0).abs() < 1e-6));
}

#[test]
fn dspark_conf_feat_head_npz_roundtrip() {
    let tmp = TempDir::new("conf_npz");
    let npz_path = tmp.path().join("dspark_conf_feat_head.npz");

    let expected: [[f64; 4]; 5] = [
        [-0.4363855683955308, 0.644479163335242, -0.0790887773439636, 0.4781698764742208],
        [-0.4405674808029716, 0.4412136164117094, -0.13848904582820223, 0.6415559520715848],
        [-0.28616052797302016, 0.5046877756688919, -0.18213230720840556, 0.6763317450089136],
        [-0.4033357581240862, 0.40269225182785895, -0.1350309694469118, 0.6788187952704628],
        [-0.33770868513031826, 0.2867470022559299, -0.0700186012289735, 0.6615697365127924],
    ];

    let mut npy = Vec::new();
    let dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (5, 4), }\n";
    npy.extend_from_slice(b"\x93NUMPY\x01\x00");
    npy.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    npy.extend_from_slice(dict.as_bytes());
    for row in &expected {
        for &v in row {
            npy.extend_from_slice(&v.to_le_bytes());
        }
    }

    let file = File::create(&npz_path).unwrap();
    let mut zw = zip::ZipWriter::new(file);
    zw.start_file("w.npy", zip::write::SimpleFileOptions::default())
        .unwrap();
    zw.write_all(&npy).unwrap();
    zw.finish().unwrap();

    let loaded = ConfFeatHead::load_from_model_dir(tmp.path()).unwrap();
    assert_eq!(loaded.weights, expected);
}

#[test]
fn dsv4_chat_template_thinking_off_thinking_on_dsml_and_tokenizer() {
    // 1. Thinking OFF: zero <think>, zero Reasoning Effort, ends with <｜Assistant｜></think>.
    let msgs = vec![
        json!({"role": "system", "content": "Be concise."}),
        json!({"role": "user", "content": "What is 2+2?"}),
    ];
    let p_off = render_dsv4_chat_prompt(
        &msgs,
        &ChatFormatOptions {
            enable_thinking: false,
            reasoning_effort: None,
            add_generation_prompt: true,
            drop_thinking: true,
            add_bos_token: true,
        },
    )
    .unwrap();
    assert_eq!(
        p_off,
        format!("{BOS_TOKEN}Be concise.{USER_SP_TOKEN}What is 2+2?{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}")
    );
    assert!(!p_off.contains(THINKING_START_TOKEN));
    assert!(!p_off.contains("Reasoning Effort:"));

    // 2. Thinking ON with ReasoningEffort::High and mid-conversation system message.
    let msgs_mid = vec![
        json!({"role": "user", "content": "First."}),
        json!({"role": "assistant", "reasoning_content": "old thought", "content": "Reply."}),
        json!({"role": "system", "content": "Mid-turn rule."}),
        json!({"role": "user", "content": "Second."}),
    ];
    let p_on = render_dsv4_chat_prompt(
        &msgs_mid,
        &ChatFormatOptions {
            enable_thinking: true,
            reasoning_effort: Some(ReasoningEffort::High),
            add_generation_prompt: true,
            drop_thinking: true,
            add_bos_token: true,
        },
    )
    .unwrap();
    assert_eq!(
        p_on,
        format!(
            "{BOS_TOKEN}{}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}",
            format!("{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}")
        )
    );
    assert!(!p_on.contains("old thought"));
    assert!(!p_on.contains(SYSTEM_SP_TOKEN));

    let p_mid_chat = render_dsv4_chat_prompt(
        &msgs_mid,
        &ChatFormatOptions {
            enable_thinking: false,
            add_generation_prompt: true,
            drop_thinking: true,
            add_bos_token: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        p_mid_chat,
        format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
        )
    );
    assert!(!p_mid_chat.contains(SYSTEM_SP_TOKEN));

    // 3. Tools + DSML rendering (V4 tags without leading space).
    let msgs_tools = vec![
        json!({
            "role": "system",
            "content": "Sys",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]
        }),
        json!({"role": "user", "content": "Weather?"}),
        json!({
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Tel Aviv\",\"days\":3}"
                }
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "25C sunny"}),
    ];
    let p_tools = render_dsv4_chat_prompt(
        &msgs_tools,
        &ChatFormatOptions {
            enable_thinking: false,
            ..ChatFormatOptions::default()
        },
    )
    .unwrap();
    assert!(p_tools.contains("<｜DSML｜tool_calls>"));
    assert!(p_tools.contains("<｜DSML｜invoke name=\"get_weather\">"));
    assert!(p_tools.contains("<｜DSML｜parameter name=\"city\" string=\"true\">Tel Aviv</｜DSML｜parameter>"));
    assert!(p_tools.contains("<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>"));
    assert!(p_tools.contains("<tool_result>25C sunny</tool_result>"));

    // 4. Completion parsing + thinking-off leak enforcement.
    assert!(parse_dsv4_completion("4", false).is_ok());
    assert!(parse_dsv4_completion("<think>secret</think>4", false).is_err());
    assert!(parse_dsv4_completion("secret</think>4", false).is_err());

    let parsed_tc = parse_dsv4_completion(
        "plan</think>Calling\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">TLV</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>",
        true,
    )
    .unwrap();
    assert_eq!(parsed_tc.reasoning_content, "plan");
    assert_eq!(parsed_tc.content, "Calling");
    assert_eq!(parsed_tc.tool_calls.len(), 1);
    assert_eq!(parsed_tc.tool_calls[0]["function"]["name"], "get_weather");

    // 5. Full Dsv4ChatTokenizer round-trip using a synthetic HuggingFace tokenizer.json.
    let tmp = TempDir::new("tok_json");
    let vocab_entries: Vec<(&str, u32)> = vec![
        ("<｜begin▁of▁sentence｜>", 0),
        ("<｜end▁of▁sentence｜>", 1),
        ("<｜▁pad▁｜>", 2),
        ("hello", 3),
        ("world", 4),
        (" ", 5),
        ("<｜User｜>", 6),
        ("<｜Assistant｜>", 7),
        ("<｜System｜>", 8),
        ("<think>", 9),
        ("</think>", 10),
    ];
    let mut vocab = BTreeMap::new();
    let mut added = Vec::new();
    for &(tok, id) in &vocab_entries {
        vocab.insert(tok, id);
        if tok.starts_with('<') {
            added.push(json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<｜▁pad▁｜>"
        }
    });
    fs::write(
        tmp.path().join("tokenizer.json"),
        serde_json::to_vec(&tok_json).unwrap(),
    )
    .unwrap();

    let tok = Dsv4ChatTokenizer::from_model_dir(tmp.path()).unwrap();
    assert_eq!(tok.eos_token_id(), 1);
    assert_eq!(tok.vocab_size(), vocab_entries.len());

    let ids_off = tok
        .encode_chat(&[json!({"role": "user", "content": "hello"})], false, true)
        .unwrap();
    assert_eq!(ids_off, vec![0, 6, 3, 7, 10]); // BOS, User, hello, Assistant, </think>
    assert!(!ids_off.contains(&9)); // NO <think>

    let ids_on = tok
        .encode_chat(&[json!({"role": "user", "content": "hello"})], true, true)
        .unwrap();
    assert_eq!(ids_on.first(), Some(&0));
    assert_eq!(ids_on.last(), Some(&9)); // ends with <think>

    // Verify ChatTokenizer trait dispatch: encode_raw, decode_tokens_with_specials, and think IDs.
    let trait_tok: &dyn ChatTokenizer = &tok;
    assert_eq!(trait_tok.encode_raw("hello world", false).unwrap(), vec![3, 4]);
    assert_eq!(trait_tok.think_start_token_id(), Some(9));
    assert_eq!(trait_tok.think_end_token_id(), Some(10));
    assert_eq!(trait_tok.decode_tokens(&[10]).unwrap(), "");
    assert_eq!(
        trait_tok.decode_tokens_with_specials(&[10]).unwrap(),
        THINKING_END_TOKEN
    );
    let with_specials = trait_tok
        .decode_tokens_with_specials(&[9, 3, 10, 4])
        .unwrap();
    assert!(with_specials.contains(THINKING_START_TOKEN));
    assert!(with_specials.contains(THINKING_END_TOKEN));
    assert!(with_specials.contains("hello"));
    assert!(with_specials.contains("world"));

    // verify_non_thinking_output rejects leaked <think> (9) or </think> (10).
    assert!(tok.verify_non_thinking_output(&[3, 4]).is_ok());
    assert!(tok.verify_non_thinking_output(&[9, 3, 10]).is_err());
}

#[test]
fn dsml_malformed_invoke_with_multibyte_utf8_returns_err_without_panic() {
    let bad_body = format!("{}<｜DSML｜ bad_tag_tail", "｜".repeat(11));
    assert!(!bad_body.is_char_boundary(32));
    let completion = format!("Calling\n\n<｜DSML｜tool_calls>\n{bad_body}\n</｜DSML｜tool_calls>");
    let err = parse_dsv4_completion(&completion, false).unwrap_err();
    match err {
        EngineError::Config { field, reason } => {
            assert_eq!(field, "dsml.invoke");
            assert!(
                reason.contains("｜"),
                "expected error snippet to preserve multibyte DSML chars, got: {reason}"
            );
        }
        other => panic!("expected EngineError::Config for malformed DSML invoke, got {other:?}"),
    }

    let dsml_body = "<｜DSML｜ bad_tag_prefix1> <｜DSML｜ extra_tag_name>";
    assert!(!dsml_body.is_char_boundary(32));
    let completion2 = format!("Calling\n\n<｜DSML｜tool_calls>\n{dsml_body}\n</｜DSML｜tool_calls>");
    assert!(matches!(
        parse_dsv4_completion(&completion2, false),
        Err(EngineError::Config { ref field, .. }) if field == "dsml.invoke"
    ));
}

#[test]
fn extended_config_fails_loudly_on_missing_required_fields() {
    let base_full = || -> Value {
        json!({
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "text_config": {
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 5,
                "dspark_noise_token_id": 128799,
                "dspark_target_layer_ids": [37, 38, 39],
                "dspark_markov_rank": 256
            }
        })
    };

    assert!(parse_extended_config_str(&base_full().to_string(), "full").is_ok());

    for key in ["bos_token_id", "eos_token_id"] {
        let mut v = base_full();
        v.as_object_mut().unwrap().remove(key);
        let err = parse_extended_config_str(&v.to_string(), key).unwrap_err();
        assert!(
            matches!(err, EngineError::MissingField { ref field } if field == key),
            "expected MissingField({key}), got {err:?}"
        );
    }
    {
        let mut v = base_full();
        v.as_object_mut().unwrap().remove("pad_token_id");
        let parsed = parse_extended_config_str(&v.to_string(), "pad_token_id").unwrap();
        assert_eq!(parsed.pad_token_id, parsed.eos_token_id);
    }

    for key in [
        "dspark_block_size",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "dspark_markov_rank",
    ] {
        let mut v = base_full();
        v["text_config"].as_object_mut().unwrap().remove(key);
        let err = parse_extended_config_str(&v.to_string(), key).unwrap_err();
        assert!(
            matches!(err, EngineError::MissingField { ref field } if field == key),
            "expected MissingField({key}), got {err:?}"
        );
    }

    let minimal = json!({
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "num_nextn_predict_layers": 0
        }
    });
    let ext = parse_extended_config_str(&minimal.to_string(), "minimal").unwrap();
    assert_eq!((ext.bos_token_id, ext.eos_token_id, ext.pad_token_id), (0, 1, 2));
    assert!(ext.dspark_target_layer_ids.is_empty());
}

#[test]
fn real_deepseek_tokenizer_chat_encoding_if_present() {
    let Some(p) = std::env::var_os("DSV4_TEST_TOKENIZER_JSON") else {
        eprintln!("skipping real_deepseek_tokenizer_chat_encoding_if_present (DSV4_TEST_TOKENIZER_JSON not set)");
        return;
    };
    let path = PathBuf::from(p);
    if !path.is_file() {
        eprintln!("skipping real_deepseek_tokenizer_chat_encoding_if_present (file missing)");
        return;
    }

    let tok = Dsv4ChatTokenizer::from_model_dir(&path).unwrap();
    let msgs = vec![json!({"role": "user", "content": "Say hello in one word."})];
    let ids_off = tok.encode_chat(&msgs, false, true).unwrap();
    let ts_id = tok.think_start_token_id().unwrap();
    let te_id = tok.think_end_token_id().unwrap();
    assert!(!ids_off.contains(&ts_id));
    assert_eq!(ids_off.last(), Some(&te_id));

    let ids_on = tok.encode_chat(&msgs, true, true).unwrap();
    assert_eq!(ids_on.last(), Some(&ts_id));
}

#[test]
fn mxfp8_blackwell_128x4_scale_swizzle_1d_and_2d_parity() {
    for &(rows, cols) in &[(256usize, 256usize), (512, 384), (160, 160), (64, 128)] {
        let n_row_blocks = rows / 32;
        let num_scale_cols = cols / 32;
        let scales_2d: Vec<u8> = (0..n_row_blocks * num_scale_cols)
            .map(|i| 100 + ((i * 19 + 7) % 53) as u8)
            .collect();

        let mut scales_1d = vec![0u8; rows * num_scale_cols];
        for m in 0..rows {
            let rb = m / 32;
            scales_1d[m * num_scale_cols..(m + 1) * num_scale_cols]
                .copy_from_slice(&scales_2d[rb * num_scale_cols..(rb + 1) * num_scale_cols]);
        }

        let sw_from_2d = expand_and_swizzle_mxfp8_2d_scales_to_128x4(&scales_2d, rows, cols).unwrap();
        let sw_from_1d = swizzle_mxfp8_scales_1d_to_128x4(&scales_1d, rows, cols).unwrap();
        assert_eq!(sw_from_2d, sw_from_1d);
        assert_eq!(sw_from_2d.num_m_tiles, rows.div_ceil(BLACKWELL_SF_TILE_M));
        assert_eq!(
            sw_from_2d.num_k_tiles,
            num_scale_cols.div_ceil(BLACKWELL_SF_TILE_K)
        );
        assert_eq!(
            sw_from_2d.data.len(),
            sw_from_2d.num_m_tiles * sw_from_2d.num_k_tiles * 32 * 4 * 4
        );

        let mut ref_swizzled = vec![0u8; sw_from_2d.data.len()];
        for m in 0..rows {
            let m_tile = m / 128;
            let inner_m = (m / 32) % 4;
            let outer_m = m % 32;
            for ks in 0..num_scale_cols {
                let k_tile = ks / 4;
                let inner_k = ks % 4;
                let idx = (((m_tile * sw_from_2d.num_k_tiles + k_tile) * 32 + outer_m) * 4
                    + inner_m)
                    * 4
                    + inner_k;
                ref_swizzled[idx] = scales_2d[(m / 32) * num_scale_cols + ks];
            }
        }
        assert_eq!(sw_from_2d.data, ref_swizzled, "swizzle mismatch for ({rows}, {cols})");

        let unpacked = unswizzle_mxfp8_128x4_scales(&sw_from_2d).unwrap();
        assert_eq!(unpacked, scales_1d);
    }

    let rows_dec = 6usize;
    let cols_dec = 192usize;
    let dec_scales_1d: Vec<u8> = (0..rows_dec * (cols_dec / 32))
        .map(|i| 110 + (i as u8))
        .collect();
    let sw_dec = swizzle_mxfp8_scales_1d_to_128x4(&dec_scales_1d, rows_dec, cols_dec).unwrap();
    assert_eq!((sw_dec.num_m_tiles, sw_dec.num_k_tiles), (1, 2));
    assert_eq!(unswizzle_mxfp8_128x4_scales(&sw_dec).unwrap(), dec_scales_1d);

    let tmp = TempDir::new("mxfp8_swizzle_e2e");
    let (w_rows, w_cols) = (256usize, 512usize);
    let w_data: Vec<u8> = (0..w_rows * w_cols).map(|i| ((i * 11) % 120) as u8).collect();
    let s_data: Vec<u8> = (0..(w_rows / 32) * (w_cols / 32))
        .map(|i| 115 + (i % 29) as u8)
        .collect();
    write_safetensors_file(
        &tmp.path().join("model.safetensors"),
        &[
            ("layers.2.attn.wq_b.weight", "F8_E4M3", &[w_rows, w_cols], &w_data),
            (
                "layers.2.attn.wq_b.scale",
                "F8_E8M0",
                &[w_rows / 32, w_cols / 32],
                &s_data,
            ),
        ],
    );
    let idx = CheckpointIndex::open(tmp.path()).unwrap();
    let loader = FileWeightLoader::new(2, 1).unwrap();
    for mode in [
        Mxfp8ShardMode::Replicated,
        Mxfp8ShardMode::ColumnParallel,
        Mxfp8ShardMode::RowParallel,
    ] {
        let mxfp8 = loader.load_mxfp8(&idx, "layers.2.attn.wq_b", mode).unwrap();
        let sw = mxfp8.swizzle_scales_blackwell_128x4().unwrap();
        let (loc_r, loc_c) = (mxfp8.weight.shape[0], mxfp8.weight.shape[1]);
        assert_eq!((sw.rows, sw.cols), (loc_r, loc_c));
        let unpacked = unswizzle_mxfp8_128x4_scales(&sw).unwrap();
        for m in 0..loc_r {
            let rb = m / 32;
            let k_blk = loc_c / 32;
            assert_eq!(
                &unpacked[m * k_blk..(m + 1) * k_blk],
                &mxfp8.scale.data[rb * k_blk..(rb + 1) * k_blk]
            );
        }
    }
}

#[test]
fn double_buffered_direct_reader_unaligned_offsets_eof_tails_and_spans() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|h| h.is_dir())
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!(
        ".dsv4_loader_db_test_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).unwrap();
    let _cleanup = TempDir { path: dir.clone() };

    let default_reader = DoubleBufferedDirectReader::default_128mb().unwrap();
    assert_eq!(default_reader.total_bytes(), DEFAULT_DOUBLE_BUFFER_BYTES);
    assert_eq!(default_reader.slot_bytes(), 64 * 1024 * 1024);
    drop(default_reader);

    let file_len = 33 * DIRECT_ALIGN + 2745;
    let reference: Vec<u8> = (0..file_len)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 7).wrapping_mul(17)) & 0xFF) as u8)
        .collect();
    let file_path = dir.join("unaligned_payload.bin");
    fs::write(&file_path, &reference).unwrap();

    for prefer_direct in [true, false] {
        let f = DirectReadFile::open(&file_path, prefer_direct, false).unwrap();
        assert_eq!(f.file_size(), file_len as u64);

        let mut reader = DoubleBufferedDirectReader::new(32 * 1024).unwrap();
        assert_eq!(reader.slot_bytes(), 16 * 1024);
        assert_eq!(reader.total_bytes(), 32 * 1024);

        let mut got = vec![0u8; file_len];
        reader.read_exact_at(&f, 0, &mut got).unwrap();
        assert_eq!(got, reference, "full read mismatch (prefer_direct={prefer_direct})");
        assert!(reader.chunks_streamed() >= 9);

        let mut tail = vec![0u8; file_len - 317];
        reader.read_exact_at(&f, 317, &mut tail).unwrap();
        assert_eq!(&tail[..], &reference[317..]);

        let mut mid = vec![0u8; 41_028];
        reader.read_exact_at(&f, 4095, &mut mid).unwrap();
        assert_eq!(&mid[..], &reference[4095..4095 + 41_028]);

        let mut small = vec![0u8; 2223];
        reader.read_exact_at(&f, 777, &mut small).unwrap();
        assert_eq!(&small[..], &reference[777..777 + 2223]);
        reader.read_exact_at(&f, 1234, &mut []).unwrap();

        let mut oob = vec![0u8; 2000];
        assert!(matches!(
            reader.read_exact_at(&f, (file_len - 500) as u64, &mut oob),
            Err(EngineError::Io { .. })
        ));

        let mut seen_chunks = 0usize;
        let err = reader
            .stream_range(&f, 100, file_len - 100, |_rel, _slice| {
                seen_chunks += 1;
                if seen_chunks == 2 {
                    return Err(EngineError::Capacity("intentional abort".to_owned()));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(err, EngineError::Capacity(_)));
        let mut after_err = vec![0u8; file_len - 513];
        reader.read_exact_at(&f, 513, &mut after_err).unwrap();
        assert_eq!(&after_err[..], &reference[513..]);

        let spans: Vec<(u64, usize)> = vec![
            (0, 0),
            (13, 3000),
            (3500, 4100),
            (18_000, 9000),
            (100_000, 7777),
            ((file_len - 2745) as u64, 2745),
        ];
        let mut collected: Vec<(usize, Vec<u8>)> = Vec::new();
        reader
            .stream_spans(&f, &spans, |idx, bytes| {
                collected.push((idx, bytes.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(collected.len(), spans.len());
        for (i, &(off, len)) in spans.iter().enumerate() {
            assert_eq!(collected[i].0, i);
            assert_eq!(
                &collected[i].1[..],
                &reference[off as usize..off as usize + len],
                "span {i} mismatch (prefer_direct={prefer_direct})"
            );
        }
    }
}

#[test]
fn file_weight_loader_double_buffered_parity_fp8_and_mxfp8() {
    let tmp = TempDir::new("db_loader_parity");

    let emb: Vec<u16> = (0..64 * 512)
        .map(|i| bf16::from_f32(((i % 97) as f32 - 48.0) * 0.02).to_bits())
        .collect();
    let mxfp8_w: Vec<u8> = (0..128 * 512).map(|i| ((i * 29 + 5) % 120) as u8).collect();
    let mxfp8_s: Vec<u8> = (0..4 * 16).map(|i| 118 + (i % 23) as u8).collect();
    let fp8_w: Vec<u8> = (0..256 * 512).map(|i| ((i * 13 + 3) % 120) as u8).collect();
    let fp8_s: Vec<u8> = (0..2 * 4).map(|i| 125 + i as u8).collect();

    let shard_path = tmp.path().join("model.safetensors");
    write_safetensors_file(
        &shard_path,
        &[
            ("embed.weight", "BF16", &[64, 512], bytemuck::cast_slice(&emb)),
            ("mxfp8.weight", "F8_E4M3", &[128, 512], &mxfp8_w),
            ("mxfp8.scale", "F8_E8M0", &[4, 16], &mxfp8_s),
            ("fp8_128.weight", "F8_E4M3", &[256, 512], &fp8_w),
            ("fp8_128.weight_scale_inv", "F8_E8M0", &[2, 4], &fp8_s),
        ],
    );
    let idx = CheckpointIndex::open(tmp.path()).unwrap();

    let emb_loc = idx.locate_tensor("embed.weight").unwrap();
    assert_eq!(
        read_tensor_bytes_from_file(&emb_loc.file, &emb_loc).unwrap(),
        bytemuck::cast_slice::<u16, u8>(&emb)
    );

    for tp_rank in 0..2usize {
        let base_loader = FileWeightLoader::new(2, tp_rank)
            .unwrap()
            .with_double_buffer(false);

        for prefer_direct in [true, false] {
            let db_small = FileWeightLoader::new(2, tp_rank)
                .unwrap()
                .with_direct_io(prefer_direct)
                .with_double_buffer(true)
                .with_double_buffer_bytes(32 * 1024);

            assert_eq!(
                db_small.load_tensor(&idx, "embed.weight").unwrap(),
                base_loader.load_tensor(&idx, "embed.weight").unwrap()
            );
            for axis in [Some(0), Some(1)] {
                assert_eq!(
                    db_small.load_tensor_tp_slice(&idx, "embed.weight", axis).unwrap(),
                    base_loader.load_tensor_tp_slice(&idx, "embed.weight", axis).unwrap()
                );
            }
            for mode in [
                Mxfp8ShardMode::Replicated,
                Mxfp8ShardMode::ColumnParallel,
                Mxfp8ShardMode::RowParallel,
            ] {
                assert_eq!(
                    db_small.load_mxfp8(&idx, "mxfp8", mode).unwrap(),
                    base_loader.load_mxfp8(&idx, "mxfp8", mode).unwrap()
                );
                assert_eq!(
                    db_small.load_fp8_block128(&idx, "fp8_128", mode).unwrap(),
                    base_loader.load_fp8_block128(&idx, "fp8_128", mode).unwrap()
                );
            }
        }
    }
}

#[test]
fn quantize_bf16_rows_to_fp8_e4m3fn_parity_and_edge_cases() {
    let rows = 5usize;
    let cols = 64usize;
    let mut bf16_raw = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let val = if r == 4 {
                0.0f32
            } else {
                let sign = if (r + c) % 3 == 0 { -1.0 } else { 1.0 };
                sign * ((c + 1) as f32) * (0.05 * ((r + 1) as f32))
            };
            bf16_raw.push(bf16::from_f32(val).to_bits());
        }
    }

    let (fp8, scales) = quantize_bf16_rows_to_fp8_e4m3fn(&bf16_raw, rows, cols).unwrap();
    assert_eq!(fp8.len(), rows * cols);
    assert_eq!(scales.len(), rows);
    assert_eq!(scales[4], 1.0);
    assert!(fp8[4 * cols..].iter().all(|&b| b == 0));

    let emb: Vec<f32> = (0..cols)
        .map(|c| ((((c * 53 + 11) % 61) as f32) - 30.0) * 0.02)
        .collect();
    let emb_norm = emb.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let mut best_bf16 = (f32::NEG_INFINITY, 0usize);
    let mut best_fp8 = (f32::NEG_INFINITY, 0usize);
    for r in 0..rows {
        let mut dot_bf16 = 0.0f32;
        let mut dot_fp8 = 0.0f32;
        let mut w_norm_sq = 0.0f32;
        let mut row_absmax = 0.0f32;
        for c in 0..cols {
            let w_bf16 = bf16::from_bits(bf16_raw[r * cols + c]).to_f32();
            row_absmax = row_absmax.max(w_bf16.abs());
        }
        for c in 0..cols {
            let w_bf16 = bf16::from_bits(bf16_raw[r * cols + c]).to_f32();
            let w_fp8 = fp8_e4m3fn_to_f32(fp8[r * cols + c]);
            let dq = w_fp8 * scales[r];
            assert!(
                (w_bf16 - dq).abs() <= 0.0625 * row_absmax + 1e-6,
                "row {r} col {c}: w_bf16={w_bf16}, dq={dq}, absmax={row_absmax}"
            );
            w_norm_sq += w_bf16 * w_bf16;
            dot_bf16 += w_bf16 * emb[c];
            dot_fp8 += w_fp8 * emb[c];
        }
        dot_fp8 *= scales[r];
        let denom = (w_norm_sq.sqrt() * emb_norm).max(1e-6);
        assert!(
            (dot_bf16 - dot_fp8).abs() / denom < 0.01,
            "row {r}: dot_bf16={dot_bf16}, dot_fp8={dot_fp8}, denom={denom}"
        );
        if dot_bf16 > best_bf16.0 {
            best_bf16 = (dot_bf16, r);
        }
        if dot_fp8 > best_fp8.0 {
            best_fp8 = (dot_fp8, r);
        }
    }
    assert_eq!(best_fp8.1, best_bf16.1, "top-1 argmax row must match BF16");

    let nonfinite = vec![
        bf16::NAN.to_bits(),
        bf16::INFINITY.to_bits(),
        bf16::NEG_INFINITY.to_bits(),
        bf16::from_f32(2.0).to_bits(),
    ];
    let (nf_fp8, nf_scales) = quantize_bf16_rows_to_fp8_e4m3fn(&nonfinite, 1, 4).unwrap();
    assert_eq!(&nf_fp8[..3], &[0u8, 0, 0][..]);
    assert!(nf_fp8.iter().all(|&b| (b & 0x7F) != 0x7F));
    assert!(nf_scales[0].is_finite() && nf_scales[0] > 0.0);
    assert!((fp8_e4m3fn_to_f32(nf_fp8[3]) * nf_scales[0] - 2.0).abs() < 0.05);

    let (empty_fp8, empty_scales) = quantize_bf16_rows_to_fp8_e4m3fn(&[], 0, cols).unwrap();
    assert!(empty_fp8.is_empty() && empty_scales.is_empty());

    assert!(matches!(
        quantize_bf16_rows_to_fp8_e4m3fn(&bf16_raw[..10], rows, cols),
        Err(EngineError::TensorMismatch { .. })
    ));
}

#[test]
fn quantize_bf16_rows_to_int4_sym_parity_and_edge_cases() {
    let rows = 3usize;
    let cols = 16usize;
    let mut bf16_raw = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = if r == 2 {
                0.0f32
            } else {
                ((c as f32 - 7.5) * 0.13) * ((r + 1) as f32)
            };
            bf16_raw.push(bf16::from_f32(v).to_bits());
        }
    }
    let (packed, scales) = quantize_bf16_rows_to_int4_sym(&bf16_raw, rows, cols).unwrap();
    assert_eq!(packed.len(), rows * (cols / 2));
    assert_eq!(scales.len(), rows);
    assert_eq!(scales[2], 1.0);
    assert!(packed[2 * (cols / 2)..].iter().all(|&b| b == 0));
    for r in 0..rows {
        let sc = scales[r];
        for c in 0..cols {
            let byte = packed[r * (cols / 2) + (c / 2)];
            let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            let q = ((nib as i8) << 4) >> 4;
            let dq = (q as f32) * sc;
            let orig = bf16::from_bits(bf16_raw[r * cols + c]).to_f32();
            assert!(
                (dq - orig).abs() <= sc * 0.51 + 1e-5,
                "r={r} c={c} dq={dq} orig={orig} sc={sc}"
            );
        }
    }
    assert!(matches!(
        quantize_bf16_rows_to_int4_sym(&bf16_raw[..3], 1, 3),
        Err(EngineError::TensorMismatch { .. })
    ));
}

#[test]
fn drafter_main_proj_column_parallel_shard_mode_selection() {
    use dsv4_loader::drafter_main_proj_shard_mode;

    assert_eq!(drafter_main_proj_shard_mode(5120, 1), Mxfp8ShardMode::Replicated);
    assert_eq!(drafter_main_proj_shard_mode(5120, 2), Mxfp8ShardMode::ColumnParallel);
    assert_eq!(drafter_main_proj_shard_mode(5120, 4), Mxfp8ShardMode::ColumnParallel);
    assert_eq!(drafter_main_proj_shard_mode(5120, 8), Mxfp8ShardMode::ColumnParallel);
    assert_eq!(drafter_main_proj_shard_mode(5120, 3), Mxfp8ShardMode::Replicated);
    assert_eq!(drafter_main_proj_shard_mode(96, 2), Mxfp8ShardMode::Replicated);
}

#[test]
fn dsv4_official_flash_0731_golden_chat_fixtures() {
    use dsv4_loader::{render_dsv4_chat_prompt_from_json, Dsv4ChatTokenizer};

    let cases = [
        (
            1,
            include_str!("fixtures/test_input_1.json"),
            include_str!("fixtures/test_output_1.txt"),
            true,
        ),
        (
            2,
            include_str!("fixtures/test_input_2.json"),
            include_str!("fixtures/test_output_2.txt"),
            true,
        ),
        (
            3,
            include_str!("fixtures/test_input_3.json"),
            include_str!("fixtures/test_output_3.txt"),
            true,
        ),
        (
            4,
            include_str!("fixtures/test_input_4.json"),
            include_str!("fixtures/test_output_4.txt"),
            false,
        ),
    ];

    let maybe_tok = std::env::var("DSV4_TEST_TOKENIZER_JSON")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|p| Dsv4ChatTokenizer::from_model_dir(Path::new(&p)).expect("DSV4_TEST_TOKENIZER_JSON"));

    for (id, inp, expected, enable_thinking) in cases {
        let opts = ChatFormatOptions {
            enable_thinking,
            ..Default::default()
        };
        let rendered = render_dsv4_chat_prompt_from_json(inp, &opts)
            .unwrap_or_else(|e| panic!("fixture {id} failed render_dsv4_chat_prompt_from_json: {e}"));
        assert_eq!(rendered, expected, "fixture {id} byte mismatch (from_json)");

        if matches!(id, 2 | 4) {
            let msgs: Vec<Value> = serde_json::from_str(inp).unwrap();
            let rendered_val = render_dsv4_chat_prompt(&msgs, &opts)
                .unwrap_or_else(|e| panic!("fixture {id} failed render_dsv4_chat_prompt: {e}"));
            assert_eq!(rendered_val, expected, "fixture {id} byte mismatch (Value)");
        }

        if let Some(ref tok) = maybe_tok {
            let expected_ids = tok.encode_raw(expected, false).unwrap();
            let rendered_ids = tok.encode_raw(&rendered, false).unwrap();
            assert_eq!(rendered_ids, expected_ids, "fixture {id} token-ID mismatch");
        }
    }
}

#[test]
fn dsv4_reasoning_effort_low_high_max_prefixes_and_no_system_token() {
    use dsv4_loader::{REASONING_EFFORT_HIGH, REASONING_EFFORT_MAX, SYSTEM_SP_TOKEN};

    let msgs = vec![json!({"role": "user", "content": "Solve x^2 = 4."})];
    let render = |effort: Option<ReasoningEffort>| {
        render_dsv4_chat_prompt(
            &msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: effort,
                add_generation_prompt: true,
                ..Default::default()
            },
        )
        .unwrap()
    };

    let low = render(Some(ReasoningEffort::Low));
    let high = render(Some(ReasoningEffort::High));
    let max = render(Some(ReasoningEffort::Max));

    assert_ne!(low, high);
    assert_ne!(high, max);
    assert_ne!(low, max);

    assert!(!low.contains(SYSTEM_SP_TOKEN));
    assert!(!high.contains(SYSTEM_SP_TOKEN));
    assert!(!max.contains(SYSTEM_SP_TOKEN));

    assert!(low.starts_with(&format!("{BOS_TOKEN}{USER_SP_TOKEN}")));
    assert!(high.starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}")));
    assert!(max.starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}")));
}

#[test]
fn dsv4_preceding_developer_and_tool_schema_float_parity() {
    let dev_msgs = vec![
        json!({"role": "developer", "content": "Answer briefly."}),
        json!({"role": "user", "content": "Count three."}),
    ];

    // Thinking mode without tools: preceding developer dropped; effort prefix remains at index 0.
    assert_eq!(
        render_dsv4_chat_prompt(
            &dev_msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::Low),
                ..Default::default()
            }
        )
        .unwrap(),
        format!("{BOS_TOKEN}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
    );
    assert_eq!(
        render_dsv4_chat_prompt(
            &dev_msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::High),
                ..Default::default()
            }
        )
        .unwrap(),
        format!(
            "{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
        )
    );
    assert_eq!(
        render_dsv4_chat_prompt(
            &dev_msgs,
            &ChatFormatOptions {
                enable_thinking: true,
                reasoning_effort: Some(ReasoningEffort::Max),
                ..Default::default()
            }
        )
        .unwrap(),
        format!(
            "{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
        )
    );

    // Chat mode keeps preceding developer.
    assert_eq!(
        render_dsv4_chat_prompt(
            &dev_msgs,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            }
        )
        .unwrap(),
        format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
        )
    );

    // Thinking mode WITH tools keeps preceding developer.
    let dev_tools = vec![
        json!({
            "role": "system",
            "content": "",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "measure",
                    "description": "Return a length.",
                    "parameters": {
                        "type": "object",
                        "properties": {"length": {"type": "number"}}
                    }
                }
            }]
        }),
        json!({"role": "developer", "content": "Answer briefly."}),
        json!({"role": "user", "content": "Count three."}),
    ];
    let rendered_with_tools = render_dsv4_chat_prompt(
        &dev_tools,
        &ChatFormatOptions {
            enable_thinking: true,
            reasoning_effort: Some(ReasoningEffort::High),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rendered_with_tools.contains(&format!(
        "{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
    )));

    // Tool schema numeric literals match CPython json.dumps formatting.
    let float_cases = [
        ("0.25", "0.25"),
        ("0.0001", "0.0001"),
        ("1e-5", "1e-05"),
        ("1e-6", "1e-06"),
        ("1e-7", "1e-07"),
        ("1.5e-6", "1.5e-06"),
        ("-1e-6", "-1e-06"),
        ("0.0", "0.0"),
        ("-0.0", "-0.0"),
        ("1.0", "1.0"),
        ("1e15", "1000000000000000.0"),
        ("1e16", "1e+16"),
        ("1e20", "1e+20"),
        ("1e-100", "1e-100"),
    ];
    for (raw_num, expected_num) in float_cases {
        let payload = format!(
            r#"{{
                "messages": [{{"role": "user", "content": "Count three."}}],
                "tools": [{{
                    "type": "function",
                    "function": {{
                        "name": "measure",
                        "description": "Return a length.",
                        "parameters": {{
                            "type": "object",
                            "properties": {{
                                "length": {{"type": "number", "minimum": {raw_num}}}
                            }}
                        }}
                    }}
                }}]
            }}"#
        );
        let rendered = render_dsv4_chat_prompt_from_json(
            &payload,
            &ChatFormatOptions {
                enable_thinking: false,
                ..Default::default()
            },
        )
        .unwrap();
        let expected_schema = format!(
            r#"{{"name": "measure", "description": "Return a length.", "parameters": {{"type": "object", "properties": {{"length": {{"type": "number", "minimum": {expected_num}}}}}}}}}"#
        );
        assert!(
            rendered.contains(&expected_schema),
            "raw={raw_num} expected schema {expected_schema} not found in:\n{rendered}"
        );
    }
}
