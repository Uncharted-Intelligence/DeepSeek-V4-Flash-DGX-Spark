// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use clap::Parser;
use dsv4_core::{EngineConfig, MetricsRegistry, ModelConfig};
use dsv4_loader::ChatTokenizer;
use dsv4_model::mock::{build_mock_runtime, sample_v4_flash_model_config, MockTokenizer};
use dsv4_model::{GenerateRequest, InferenceRuntime, TokenDelta};
use dsv4_server::{
    build_router, build_router_with_max_logprobs, parse_dsv4_dsml_tool_calls, ServeCli, ServerState,
};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

async fn spawn_runtime_server(
    runtime: Arc<dyn InferenceRuntime>,
    metrics: Arc<MetricsRegistry>,
    max_logprobs: Option<usize>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let state = ServerState {
        model_id: "deepseek-v4-flash".to_owned(),
        max_model_len: 32_768,
        metrics,
        runtime: Some(runtime),
    };
    let router = match max_logprobs {
        Some(cap) => build_router_with_max_logprobs(state, cap),
        None => build_router(state),
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (addr, handle)
}

async fn spawn_test_server(scripted_tokens: Vec<u32>) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let (runtime, metrics) = build_mock_runtime(scripted_tokens, 4, true).unwrap();
    spawn_runtime_server(runtime, metrics, None).await
}

async fn http_raw(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await.unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body_raw) = text.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();

    let is_chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let decoded_body = if is_chunked {
        decode_chunked(body_raw)
    } else {
        body_raw.to_owned()
    };
    (status, head.to_owned(), decoded_body)
}

async fn post_json_raw(addr: SocketAddr, path: &str, body: &Value) -> (u16, String, String) {
    http_raw(addr, "POST", path, Some(&body.to_string())).await
}

async fn post_json(addr: SocketAddr, path: &str, body: &Value) -> (u16, Value) {
    let (status, _, raw) = post_json_raw(addr, path, body).await;
    (status, serde_json::from_str(&raw).unwrap())
}

fn parse_sse_chunks(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter(|f| !f.is_empty())
        .filter_map(|frame| {
            let data = frame.strip_prefix("data: ").expect("SSE data: prefix");
            if data == "[DONE]" {
                None
            } else {
                Some(serde_json::from_str(data).unwrap())
            }
        })
        .collect()
}

fn parse_cli(args: &[&str]) -> ServeCli {
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push("dsv4-serve");
    full.extend_from_slice(args);
    ServeCli::try_parse_from(full).unwrap()
}

fn decode_chunked(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_hex, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(len_hex.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = &rest[n + 2..];
    }
    out
}

#[tokio::test]
async fn models_health_and_idle_metrics_contract() {
    let (addr, server) = spawn_test_server(vec![6, 1]).await;

    let (status, _, body) = http_raw(addr, "GET", "/v1/models", None).await;
    assert_eq!(status, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "deepseek-v4-flash");
    assert_eq!(models["data"][0]["owned_by"], "dsv4");
    assert_eq!(models["data"][0]["max_model_len"], 32_768);

    let (status, _, body) = http_raw(addr, "GET", "/health", None).await;
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["status"], "ok");

    let (status, headers, metrics) = http_raw(addr, "GET", "/metrics", None).await;
    assert_eq!(status, 200);
    assert!(headers.to_ascii_lowercase().contains("text/plain"));
    for expected in [
        "vllm:num_requests_running 0\n",
        "vllm:num_requests_waiting 0\n",
        "vllm:prefix_cache_queries_total 0\n",
        "vllm:prefix_cache_hits_total 0\n",
        "vllm:generation_tokens_total 0\n",
        "vllm:spec_decode_num_drafts_total 0\n",
        "vllm:spec_decode_num_draft_tokens_total 0\n",
        "vllm:spec_decode_num_accepted_tokens_total 0\n",
        "vllm:request_success_total 0\n",
    ] {
        assert!(metrics.contains(expected), "missing metric: {expected}");
    }

    server.abort();
}

#[tokio::test]
async fn sse_streaming_framing_done_and_continuous_usage() {
    // Emit "hello", " world", "!", <eos>
    let (addr, server) = spawn_test_server(vec![7, 8, 11, 1]).await;

    let req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 1234,
        "stream": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true
        },
        "cache_salt": "purr-run-0",
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, headers, body) = post_json_raw(addr, "/v1/chat/completions", &req).await;
    assert_eq!(status, 200);
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "missing SSE content-type: {headers}"
    );
    assert!(
        body.ends_with("data: [DONE]\n\n"),
        "SSE must end with data: [DONE]\\n\\n, got: {body:?}"
    );

    let frames: Vec<&str> = body.split("\n\n").filter(|f| !f.is_empty()).collect();
    assert_eq!(*frames.last().unwrap(), "data: [DONE]");

    let mut text = String::new();
    let mut reasoning_chars = 0usize;
    let mut saw_continuous_usage = false;
    let mut saw_final_usage_chunk = false;
    let mut finish_reason = None;

    for chunk in parse_sse_chunks(&body) {
        let choices = chunk["choices"].as_array().unwrap();
        if choices.is_empty() {
            let u = &chunk["usage"];
            assert!(u["completion_tokens"].as_u64().unwrap() >= 3);
            assert!(u["prompt_tokens_details"]["cached_tokens"].is_u64());
            saw_final_usage_chunk = true;
        } else {
            let d = &choices[0]["delta"];
            if let Some(r) = d.get("reasoning_content").and_then(|v| v.as_str()) {
                reasoning_chars += r.len();
            }
            if let Some(c) = d.get("content").and_then(|v| v.as_str()) {
                text.push_str(c);
                if chunk.get("usage").is_some() {
                    saw_continuous_usage = true;
                }
            }
            if let Some(f) = choices[0]["finish_reason"].as_str() {
                finish_reason = Some(f.to_owned());
            }
        }
    }

    assert_eq!(text, "hello world!");
    assert_eq!(reasoning_chars, 0);
    assert!(saw_continuous_usage);
    assert!(saw_final_usage_chunk);
    assert_eq!(finish_reason.as_deref(), Some("stop"));

    let (_, _, metrics) = http_raw(addr, "GET", "/metrics", None).await;
    assert!(metrics.contains("vllm:num_requests_running 0\n"));
    assert!(metrics.contains("vllm:num_requests_waiting 0\n"));
    assert!(metrics.contains("vllm:request_success_total 1\n"));

    server.abort();
}

#[tokio::test]
async fn thinking_off_zero_leak_and_thinking_on_separation() {
    // Scripted output intentionally contains `<think> reasoning step</think>391<eos>`.
    let (addr, server) = spawn_test_server(vec![2, 9, 10, 3, 6, 1]).await;

    // 1. Thinking OFF (non-streaming): zero reasoning_content, zero `<think>`/`</think>` leaks!
    let off_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "What is 17*23?"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": false,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, doc) = post_json(addr, "/v1/chat/completions", &off_req).await;
    assert_eq!(status, 200);
    let msg = &doc["choices"][0]["message"];
    assert_eq!(msg["content"], "391");
    assert!(msg.get("reasoning_content").is_none());
    assert!(!msg["content"].as_str().unwrap().contains("<think>"));
    assert!(!msg["content"].as_str().unwrap().contains("</think>"));

    // 1b. Thinking OFF in streaming SSE mode: zero `reasoning_content`, zero `<think>`/`</think>` leaks!
    let off_stream_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "What is 17*23?"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": true,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (st_sse, _, sse_body) = post_json_raw(addr, "/v1/chat/completions", &off_stream_req).await;
    assert_eq!(st_sse, 200);
    assert!(sse_body.ends_with("data: [DONE]\n\n"));
    let mut sse_text = String::new();
    for chunk in parse_sse_chunks(&sse_body) {
        let d = &chunk["choices"][0]["delta"];
        assert!(d.get("reasoning_content").is_none());
        if let Some(c) = d.get("content").and_then(|v| v.as_str()) {
            sse_text.push_str(c);
        }
    }
    assert_eq!(sse_text, "391");
    assert!(!sse_text.contains("<think>"));
    assert!(!sse_text.contains("</think>"));

    // 2. Thinking ON (non-streaming): reasoning separated into `reasoning_content`!
    let on_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "What is 17*23?"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": false,
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let (status, doc_on) = post_json(addr, "/v1/chat/completions", &on_req).await;
    assert_eq!(status, 200);
    let msg_on = &doc_on["choices"][0]["message"];
    assert_eq!(msg_on["reasoning_content"], " reasoning step");
    assert_eq!(msg_on["content"], "391");

    // 3. `/tokenize` renders distinct tokens for thinking on vs off.
    let tok_on_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Say hello."}],
        "add_generation_prompt": true,
        "chat_template_kwargs": {"thinking": true, "enable_thinking": true}
    });
    let tok_off_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Say hello."}],
        "add_generation_prompt": true,
        "chat_template_kwargs": {"thinking": false, "enable_thinking": false}
    });
    let (_, doc_tok_on) = post_json(addr, "/tokenize", &tok_on_req).await;
    let (_, doc_tok_off) = post_json(addr, "/tokenize", &tok_off_req).await;
    assert_ne!(doc_tok_on["tokens"], doc_tok_off["tokens"]);

    server.abort();
}

#[tokio::test]
async fn top_logprobs_64_return_tokens_as_token_ids_and_prompt_logprobs() {
    let (addr, server) = spawn_test_server(vec![7, 8, 1]).await;

    // 1. Chat completions with top_logprobs=64, return_tokens_as_token_ids, return_token_ids, prompt_logprobs=5.
    let req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "abcdef"}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": false,
        "logprobs": true,
        "top_logprobs": 64,
        "prompt_logprobs": 5,
        "return_tokens_as_token_ids": true,
        "return_token_ids": true
    });
    let (status, doc) = post_json(addr, "/v1/chat/completions", &req).await;
    assert_eq!(status, 200);
    let ch = &doc["choices"][0];
    let n_out = doc["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    let ids = ch["token_ids"].as_array().unwrap();
    assert_eq!(ids.len(), n_out);
    assert_eq!(ids, &[json!(7), json!(8), json!(1)]);

    let lp_content = ch["logprobs"]["content"].as_array().unwrap();
    assert_eq!(lp_content.len(), n_out);
    assert_eq!(lp_content[0]["token"], "token_id:7");
    assert!(lp_content[0]["logprob"].as_f64().unwrap().is_finite());
    let top64 = lp_content[0]["top_logprobs"].as_array().unwrap();
    assert_eq!(top64.len(), 64);
    assert_eq!(top64[0]["token"], "token_id:7");
    for pair in top64.windows(2) {
        assert!(pair[0]["logprob"].as_f64().unwrap() >= pair[1]["logprob"].as_f64().unwrap());
        assert!(pair[0]["token"].as_str().unwrap().starts_with("token_id:"));
    }

    let plp = doc["prompt_logprobs"].as_array().unwrap();
    let prompt_ids = doc["prompt_token_ids"].as_array().unwrap();
    assert_eq!(plp.len(), prompt_ids.len());
    assert!(plp[0].is_null());
    for pos in 1..plp.len() {
        let map = plp[pos].as_object().unwrap();
        let target_key = prompt_ids[pos].as_u64().unwrap().to_string();
        assert!(map.contains_key(&target_key), "missing target token in prompt_logprobs pos {pos}");
        let mut ranks: Vec<u64> = map
            .values()
            .filter_map(|v| v["rank"].as_u64())
            .filter(|&r| r <= 5)
            .collect();
        ranks.sort_unstable();
        assert_eq!(ranks, vec![1, 2, 3, 4, 5]);
    }

    // 2. Reject top_logprobs > 64 with 400 Bad Request.
    let bad_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": true,
        "top_logprobs": 65
    });
    let (status, _, _) = post_json_raw(addr, "/v1/chat/completions", &bad_req).await;
    assert_eq!(status, 400);

    // 3. `/v1/completions` contract (`kld_vllm.py` short-cut scoring with integer token prompt + ignore_eos).
    let cmpl_req = json!({
        "model": "deepseek-v4-flash",
        "prompt": [0, 12, 13, 14, 5],
        "max_tokens": 4,
        "temperature": 0.0,
        "prompt_logprobs": 5,
        "logprobs": 5,
        "return_token_ids": true,
        "return_tokens_as_token_ids": true,
        "ignore_eos": true
    });
    let (status, cmpl) = post_json(addr, "/v1/completions", &cmpl_req).await;
    assert_eq!(status, 200);
    assert_eq!(cmpl["prompt_token_ids"], json!([0, 12, 13, 14, 5]));
    assert_eq!(cmpl["choices"][0]["token_ids"].as_array().unwrap().len(), 4);
    assert_eq!(
        cmpl["choices"][0]["logprobs"]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    server.abort();
}

#[tokio::test]
async fn prefix_cache_hit_and_salt_isolation_over_http() {
    let (addr, server) = spawn_test_server(vec![6, 1]).await;
    let long_prompt = "A".repeat(160); // > 2 full 64-token blocks

    let send = |salt: &str| {
        json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 4,
            "temperature": 0,
            "stream": false,
            "cache_salt": salt
        })
    };

    // Call 1 under salt "s1": cold (0 cached tokens).
    let (st1, d1) = post_json(addr, "/v1/chat/completions", &send("s1")).await;
    assert_eq!(st1, 200);
    assert_eq!(d1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Call 2 under SAME salt "s1": prefix hit (128 cached tokens)!
    let (st2, d2) = post_json(addr, "/v1/chat/completions", &send("s1")).await;
    assert_eq!(st2, 200);
    assert_eq!(d2["usage"]["prompt_tokens_details"]["cached_tokens"], 128);

    // Call 3 under DIFFERENT salt "s2": isolated -> 0 cached tokens!
    let (st3, d3) = post_json(addr, "/v1/chat/completions", &send("s2")).await;
    assert_eq!(st3, 200);
    assert_eq!(d3["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (_, _, metrics) = http_raw(addr, "GET", "/metrics", None).await;
    assert!(metrics.contains("vllm:prefix_cache_hits_total 128\n"));

    server.abort();
}

#[tokio::test]
async fn four_concurrent_streams_complete_and_return_idle_gauges_to_zero() {
    let (addr, server) = spawn_test_server(vec![7, 8, 11, 1]).await;

    let mut handles = Vec::new();
    for i in 0..4 {
        handles.push(tokio::spawn(async move {
            let req = json!({
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": format!("stream {i}")}],
                "max_tokens": 16,
                "temperature": 0,
                "stream": true,
                "stream_options": {"include_usage": true},
                "cache_salt": format!("conc-{i}")
            });
            post_json_raw(addr, "/v1/chat/completions", &req).await
        }));
    }

    for h in handles {
        let (status, _, body) = h.await.unwrap();
        assert_eq!(status, 200);
        assert!(body.ends_with("data: [DONE]\n\n"));
        assert!(body.contains("hello"));
    }

    let (_, _, metrics) = http_raw(addr, "GET", "/metrics", None).await;
    assert!(metrics.contains("vllm:num_requests_running 0\n"));
    assert!(metrics.contains("vllm:num_requests_waiting 0\n"));
    assert!(metrics.contains("vllm:request_success_total 4\n"));

    server.abort();
}

#[test]
fn cli_flags_parse_and_lossy_defaults() {
    let cli = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--host",
        "127.0.0.1",
        "--port",
        "8101",
        "--tp-size",
        "2",
        "--tp-rank",
        "0",
        "--rendezvous",
        "127.0.0.1:29500",
        "--max-num-seqs",
        "4",
        "--max-model-len",
        "262144",
    ]);
    let cfg = cli.into_engine_config().unwrap();
    assert_eq!(cfg.served_model_id, "deepseek-v4-flash");
    assert_eq!(cfg.bind_addr, "127.0.0.1:8101");
    assert_eq!(cfg.tp_size, 2);
    assert_eq!(cfg.max_num_seqs, 4);
    assert_eq!(cfg.max_model_len, 262_144);
    assert!(!cfg.lossy.wide_down_tile);
    assert!(!cfg.lossy.union_top5);
    assert!(!cfg.lossy.per_req_verify_cap);

    let cli_lossy = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--lossy-wide-down-tile",
        "--lossy-union-top5",
        "--lossy-per-req-verify-cap",
    ]);
    let cfg_lossy = cli_lossy.into_engine_config().unwrap();
    assert!(cfg_lossy.lossy.wide_down_tile);
    assert!(cfg_lossy.lossy.union_top5);
    assert!(cfg_lossy.lossy.per_req_verify_cap);

    let cli_missing_rdv = parse_cli(&["--model-dir", "/models/dsv4", "--tp-size", "2"]);
    assert!(cli_missing_rdv.into_engine_config().is_err());

    let cli_bad_lp = parse_cli(&["--model-dir", "/models/dsv4", "--max-logprobs", "65"]);
    assert!(cli_bad_lp.into_engine_config().is_err());
}

#[tokio::test]
async fn null_bool_fields_raw_tokenize_zero_max_tokens_and_max_logprobs_cap() {
    let (runtime, metrics) = build_mock_runtime(vec![6, 1], 4, true).unwrap();
    let (addr, server) = spawn_runtime_server(runtime, metrics, Some(16)).await;

    // 1. Explicit JSON `null` on optional boolean fields succeeds (200, never 422).
    let null_bool_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": null,
        "ignore_eos": null,
        "logprobs": null,
        "return_tokens_as_token_ids": null,
        "return_token_ids": null,
        "stream_options": {"include_usage": null, "continuous_usage_stats": null}
    });
    let (st, _, _) = post_json_raw(addr, "/v1/chat/completions", &null_bool_req).await;
    assert_eq!(st, 200);

    // 2. `/tokenize` raw `prompt` with `add_special_tokens: false` injects NO BOS (0) or chat markers (4/5).
    let tok_raw_req = json!({
        "model": "deepseek-v4-flash",
        "prompt": "abc",
        "add_special_tokens": false
    });
    let (st_tok, doc_tok) = post_json(addr, "/tokenize", &tok_raw_req).await;
    assert_eq!(st_tok, 200);
    let toks = doc_tok["tokens"].as_array().unwrap().clone();
    assert_eq!(toks.len(), 3);
    assert!(toks.iter().all(|t| t.as_u64().unwrap() >= 12));

    // 3. `/v1/completions` rejects `max_tokens: 0` with 400 Bad Request.
    let zero_tok_req = json!({
        "model": "deepseek-v4-flash",
        "prompt": "abc",
        "max_tokens": 0
    });
    let (st_zero, _, _) = post_json_raw(addr, "/v1/completions", &zero_tok_req).await;
    assert_eq!(st_zero, 400);

    // 4. Router `--max-logprobs 16` accepts 16 and rejects 17 with 400.
    let ok_lp_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": true,
        "top_logprobs": 16
    });
    let (st_ok_lp, _, _) = post_json_raw(addr, "/v1/chat/completions", &ok_lp_req).await;
    assert_eq!(st_ok_lp, 200);

    let bad_lp_req = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": true,
        "top_logprobs": 17
    });
    let (st_bad_lp, _, _) = post_json_raw(addr, "/v1/chat/completions", &bad_lp_req).await;
    assert_eq!(st_bad_lp, 400);

    server.abort();
}

#[test]
fn cli_live_runtime_flags_and_defaults() {
    let cli_default = parse_cli(&["--model-dir", "/models/dsv4"]);
    let opts_default = cli_default.into_live_options().unwrap();
    assert!(opts_default.enable_cuda_graphs);
    assert!(opts_default.enable_spec);
    assert!((opts_default.kv_headroom_gib - 8.0).abs() < 1e-6);
    assert_eq!(opts_default.device, 0);
    assert_eq!(opts_default.engine_cfg.max_model_len, 32_768);
    assert_eq!(opts_default.prefill_chunk_size, 4096);
    assert_eq!(opts_default.decode_yield_chunk_size, 512);
    assert!(opts_default.roce_hcas.is_empty());
    assert!(opts_default.roce_gid_index.is_none());
    assert!(!opts_default.isolate_proxy_cpu);
    assert!(opts_default.confgate_multi_scale.is_none());

    let cli_explicit = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--tp-size",
        "2",
        "--tp-rank",
        "1",
        "--rendezvous",
        "127.0.0.1:29500",
        "--device",
        "0",
        "--prefill-chunk-size",
        "1024",
        "--decode-yield-chunk-size",
        "1024",
        "--kv-headroom-gib",
        "10.5",
        "--no-cuda-graphs",
        "--no-spec",
        "--roce-hcas",
        "roce0,roce1",
        "--roce-gid-index",
        "3",
        "--isolate-proxy-cpu",
    ]);
    let opts = cli_explicit.into_live_options().unwrap();
    assert!(!opts.enable_cuda_graphs);
    assert!(!opts.enable_spec);
    assert!((opts.kv_headroom_gib - 10.5).abs() < 1e-6);
    assert_eq!(opts.prefill_chunk_size, 1024);
    assert_eq!(opts.decode_yield_chunk_size, 1024);
    assert_eq!(opts.roce_hcas, vec!["roce0".to_owned(), "roce1".to_owned()]);
    assert_eq!(opts.roce_gid_index, Some(3));
    assert!(opts.isolate_proxy_cpu);

    let cli_bad_yield = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--decode-yield-chunk-size",
        "0",
    ]);
    assert!(cli_bad_yield.into_live_options().is_err());

    // Confgate refit CLI flags: `--confgate-costs`, `--confgate-coef`, `--confgate-multi-scale`, `--spec-tokens`, `--no-confgate`.
    let cli_cg = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--no-confgate",
        "--spec-tokens",
        "3",
        "--confgate-costs",
        "27.2,31.0,34.5,38.1,41.6,44.9",
        "--confgate-coef",
        "0.6,-0.5,0.65,-0.75,0.7,-0.7,0.63,-0.45,0.55,-0.46",
        "--confgate-multi-scale",
        "1.35",
    ]);
    let opts_cg = cli_cg.into_live_options().unwrap();
    assert!(!opts_cg.engine_cfg.enable_depthgate);
    assert_eq!(opts_cg.confgate_fixed_cap, Some(3));
    assert_eq!(
        opts_cg.confgate_costs.as_deref(),
        Some(&[27.2, 31.0, 34.5, 38.1, 41.6, 44.9][..])
    );
    assert_eq!(opts_cg.confgate_coef.as_ref().map(Vec::len), Some(5));
    assert!((opts_cg.confgate_multi_scale.unwrap() - 1.35).abs() < 1e-6);

    let cli_bad_cost = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--confgate-costs",
        "27.2,-1.0,34.5",
    ]);
    assert!(cli_bad_cost.into_live_options().is_err());
}

#[tokio::test]
async fn agentx_aiperf_streaming_ignore_eos_tools_and_prefix_cache_usage() {
    // Emit EOS token (`1`) immediately on step 1 -> with `ignore_eos: true`, generation MUST
    // continue for all `max_tokens` instead of stopping early!
    let (runtime, metrics) = build_mock_runtime(vec![1, 6, 7, 8, 9, 10], 4, true).unwrap();
    let (addr, server) = spawn_runtime_server(runtime, metrics, None).await;

    // Long (> 64 token) shared system prompt as OpenAI structured content array + top-level `tools`,
    // matching `aiperf` / `agentx` extra-inputs (omitted `temperature`, `ignore_eos: true`,
    // `reasoning_effort: "none"`, `chat_template_kwargs.enable_thinking: false`, `stream_options.include_usage`).
    let shared_sys = "agentx_system_context_block ".repeat(40);
    let make_agentx_req = |turn_suffix: &str, effort: Value| {
        json!({
            "model": "deepseek-v4-flash",
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": shared_sys},
                        {"type": "text", "text": "rules_block"}
                    ]
                },
                {"role": "user", "content": format!("run turn {turn_suffix}")}
            ],
            "tools": [{
                "type": "function",
                "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}
            }],
            "max_tokens": 5,
            "stream": true,
            "stream_options": {"include_usage": true},
            "ignore_eos": true,
            "cache_salt": "bench-agentx-run",
            "reasoning_effort": effort,
            "chat_template_kwargs": {"enable_thinking": false}
        })
    };

    // Turn 1 (cold): must generate all 5 tokens despite EOS on token 0, emit final usage with
    // `prompt_tokens_details.cached_tokens == 0`, zero reasoning leaks, and `[DONE]`.
    let (st1, hdr1, body1) = post_json_raw(
        addr,
        "/v1/chat/completions",
        &make_agentx_req("one", json!("none")),
    )
    .await;
    assert_eq!(st1, 200);
    assert!(hdr1.to_lowercase().contains("text/event-stream"));
    assert!(body1.contains("data: [DONE]\n\n"));
    assert!(!body1.contains("reasoning_content"));
    assert!(!body1.contains("<think>") && !body1.contains("</think>"));
    let usage1 = parse_sse_chunks(&body1)
        .into_iter()
        .find_map(|v| v.get("usage").cloned())
        .expect("Turn 1 must include final usage chunk");
    assert_eq!(usage1["completion_tokens"].as_u64(), Some(5));
    assert_eq!(usage1["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));

    // Turn 2 (warm prefix, numeric `reasoning_effort: 0`): must hit radix prefix cache and report
    // `usage.prompt_tokens_details.cached_tokens >= 64` for `overall_usage_prompt_cache_read_pct`!
    let (st2, _, body2) = post_json_raw(
        addr,
        "/v1/chat/completions",
        &make_agentx_req("two", json!(0)),
    )
    .await;
    assert_eq!(st2, 200);
    assert!(body2.contains("data: [DONE]\n\n"));
    let usage2 = parse_sse_chunks(&body2)
        .into_iter()
        .find_map(|v| v.get("usage").cloned())
        .expect("Turn 2 must include final usage chunk");
    assert_eq!(usage2["completion_tokens"].as_u64(), Some(5));
    let cached2 = usage2["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    assert!(
        cached2 >= 64,
        "expected Turn 2 cached_tokens >= 64 for AgentX cache_read_pct, got {cached2}"
    );

    server.abort();
}

struct ScriptedPiecesRuntime {
    model_cfg: ModelConfig,
    engine_cfg: EngineConfig,
    metrics: Arc<MetricsRegistry>,
    tokenizer: MockTokenizer,
    pieces: Vec<(String, bool)>,
    finish_reason: String,
    separate_eos_frame: bool,
}

impl ScriptedPiecesRuntime {
    fn new(
        pieces: Vec<(&str, bool)>,
        finish_reason: &str,
        separate_eos_frame: bool,
    ) -> (Arc<Self>, Arc<MetricsRegistry>) {
        let metrics = Arc::new(MetricsRegistry::new());
        let rt = Arc::new(Self {
            model_cfg: sample_v4_flash_model_config(4),
            engine_cfg: EngineConfig {
                model_dir: std::path::PathBuf::from("/models/dsv4-scripted"),
                ..EngineConfig::default()
            },
            metrics: Arc::clone(&metrics),
            tokenizer: MockTokenizer::new(),
            pieces: pieces
                .into_iter()
                .map(|(s, is_think)| (s.to_owned(), is_think))
                .collect(),
            finish_reason: finish_reason.to_owned(),
            separate_eos_frame,
        });
        (rt, metrics)
    }
}

impl InferenceRuntime for ScriptedPiecesRuntime {
    fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    fn engine_config(&self) -> &EngineConfig {
        &self.engine_cfg
    }

    fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
        Some(&self.tokenizer)
    }

    fn submit(
        &self,
        req: GenerateRequest,
    ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let prompt_len = req.prompt_tokens.len();
        let total = self.pieces.len();
        for (idx, (text, is_thinking)) in self.pieces.iter().enumerate() {
            let is_last = idx + 1 == total;
            let fin = if is_last && !self.separate_eos_frame {
                Some(self.finish_reason.clone())
            } else {
                None
            };
            let _ = tx.send(Ok(TokenDelta {
                token_id: 20 + idx as u32,
                text: text.clone(),
                is_thinking: *is_thinking,
                finish_reason: fin,
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                completion_tokens: idx + 1,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
        }
        if self.separate_eos_frame {
            let _ = tx.send(Ok(TokenDelta {
                token_id: 1,
                text: String::new(),
                is_thinking: false,
                finish_reason: Some(self.finish_reason.clone()),
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                completion_tokens: total,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
        }
        Ok(rx)
    }
}

async fn spawn_scripted_server(
    pieces: Vec<(&str, bool)>,
    finish_reason: &str,
    separate_eos_frame: bool,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let (runtime, metrics) = ScriptedPiecesRuntime::new(pieces, finish_reason, separate_eos_frame);
    spawn_runtime_server(runtime, metrics, None).await
}

#[test]
fn parse_dsv4_dsml_tool_calls_matches_v4_format_and_bfcl_outputs() {
    // 1. V4 DSML tool_calls with string="true" params.
    let tc_str = "\n\n<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"european_history_get_event_date\">\n\
        <｜DSML｜parameter name=\"event_name\" string=\"true\">Treaty of Tordesillas</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"format\" string=\"true\">YYYY</｜DSML｜parameter>\n\
        </｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(tc_str, "req233").expect("must parse");
    assert!(content.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_req233_0");
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "european_history_get_event_date");
    let args_233: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args_233,
        json!({"event_name": "Treaty of Tordesillas", "format": "YYYY"})
    );

    // 2. Numeric params (string="false").
    let tc_num = "\n\n<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"random_normalvariate\">\n\
        <｜DSML｜parameter name=\"mu\" string=\"false\">0</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"sigma\" string=\"false\">1</｜DSML｜parameter>\n\
        </｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(tc_num, "req111").expect("must parse");
    assert!(content.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "random_normalvariate");
    let args_111: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args_111, json!({"mu": 0, "sigma": 1}));

    // 3. Leading prose + mixed string/int/array params.
    let tc_mixed = "I'll book that for you now.\n\n<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"hotel_book\">\n\
        <｜DSML｜parameter name=\"location\" string=\"true\">New York</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"roomType\" string=\"true\">deluxe</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"nights\" string=\"false\">2</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"additional_services\" string=\"false\">[\"breakfast\"]</｜DSML｜parameter>\n\
        </｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(tc_mixed, "req93").expect("must parse");
    assert_eq!(content, "I'll book that for you now.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "hotel_book");
    let args_93: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args_93,
        json!({
            "location": "New York",
            "roomType": "deluxe",
            "nights": 2,
            "additional_services": ["breakfast"]
        })
    );

    // 4. Parallel multi-call, zero-arg call, namespace splitting, special chars & multiline JSON.
    let multi = "<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"functions::run_code\">\n\
        <｜DSML｜parameter name=\"code\" string=\"true\">print(\"a > b\")\nreturn 1</｜DSML｜parameter>\n\
        <｜DSML｜parameter name=\"opts\" string=\"false\">{\n  \"retry\": true,\n  \"limit\": 3\n}</｜DSML｜parameter>\n\
        </｜DSML｜invoke>\n\
        <｜DSML｜invoke name=\"get_time\">\n\
        </｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(multi, "multi").expect("must parse");
    assert!(content.is_empty());
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["id"], "call_multi_0");
    assert_eq!(calls[0]["namespace"], "functions");
    assert_eq!(calls[0]["function"]["name"], "run_code");
    let args_0: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args_0,
        json!({"code": "print(\"a > b\")\nreturn 1", "opts": {"retry": true, "limit": 3}})
    );
    assert_eq!(calls[1]["id"], "call_multi_1");
    assert!(calls[1].get("namespace").is_none());
    assert_eq!(calls[1]["function"]["name"], "get_time");
    assert_eq!(calls[1]["function"]["arguments"], "{}");

    // 5. Legacy <｜DSML｜function_calls> format + non-JSON string="false" fallback stays valid JSON.
    let legacy = "<｜DSML｜function_calls>\n\
        <｜DSML｜invoke name=\"lookup\">\n\
        <｜DSML｜parameter name=\"q\" string=\"false\">unquoted raw</｜DSML｜parameter>\n\
        </｜DSML｜invoke>\n\
        </｜DSML｜function_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(legacy, "leg").expect("must parse");
    assert!(content.is_empty());
    assert_eq!(calls.len(), 1);
    let args_leg: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args_leg, json!({"q": "unquoted raw"}));

    // 6. Multiple separate <｜DSML｜tool_calls> blocks in one completion.
    let two_blocks = "First step.\n\n<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"step_a\"></｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>\n\nSecond step.\n\n<｜DSML｜tool_calls>\n\
        <｜DSML｜invoke name=\"step_b\"></｜DSML｜invoke>\n\
        </｜DSML｜tool_calls>";
    let (content, calls) = parse_dsv4_dsml_tool_calls(two_blocks, "two").expect("must parse");
    assert_eq!(content, "First step.\nSecond step.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["id"], "call_two_0");
    assert_eq!(calls[0]["function"]["name"], "step_a");
    assert_eq!(calls[1]["id"], "call_two_1");
    assert_eq!(calls[1]["function"]["name"], "step_b");

    assert!(parse_dsv4_dsml_tool_calls("Just a plain answer.", "plain").is_none());
}

#[tokio::test]
async fn chat_completions_non_streaming_parses_dsv4_dsml_tool_calls() {
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "hotel_book",
            "description": "Book a hotel room",
            "parameters": {"type": "object"}
        }
    }]);

    // Case A: Pure DSML tool call -> content == null, finish_reason == "tool_calls".
    let (addr_a, server_a) = spawn_scripted_server(
        vec![
            ("\n\n<｜DSML｜tool_calls>\n", false),
            ("<｜DSML｜invoke name=\"random_normalvariate\">\n", false),
            ("<｜DSML｜parameter name=\"mu\" string=\"false\">0</｜DSML｜parameter>\n", false),
            ("<｜DSML｜parameter name=\"sigma\" string=\"false\">1</｜DSML｜parameter>\n", false),
            ("</｜DSML｜invoke>\n</｜DSML｜tool_calls>", false),
        ],
        "stop",
        true,
    )
    .await;

    let req_a = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Sample normal(0, 1)"}],
        "tools": tools,
        "max_tokens": 64,
        "temperature": 0.0,
        "stream": false,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (st, resp) = post_json(addr_a, "/v1/chat/completions", &req_a).await;
    assert_eq!(st, 200);
    let choice = &resp["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null());
    assert!(choice["message"].get("reasoning_content").is_none());
    let tc = choice["message"]["tool_calls"].as_array().expect("tool_calls array");
    assert_eq!(tc.len(), 1);
    assert_eq!(tc[0]["type"], "function");
    assert!(tc[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(tc[0]["function"]["name"], "random_normalvariate");
    let parsed_args: Value =
        serde_json::from_str(tc[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(parsed_args, json!({"mu": 0, "sigma": 1}));

    // Same server, but with `tool_choice: "none"` -> must NOT parse tool_calls, finish_reason == "stop".
    let req_none = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Sample normal(0, 1)"}],
        "tools": tools,
        "tool_choice": "none",
        "max_tokens": 64,
        "stream": false
    });
    let (st_none, resp_none) = post_json(addr_a, "/v1/chat/completions", &req_none).await;
    assert_eq!(st_none, 200);
    assert_eq!(resp_none["choices"][0]["finish_reason"], "stop");
    assert!(resp_none["choices"][0]["message"].get("tool_calls").is_none());
    assert!(resp_none["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("<｜DSML｜tool_calls>"));
    server_a.abort();

    // Case B: Leading prose + tool call -> preserves prose in content + parses tool_calls.
    let (addr_b, server_b) = spawn_scripted_server(
        vec![
            ("I'll book that for you now.", false),
            ("\n\n<｜DSML｜tool_calls>\n", false),
            ("<｜DSML｜invoke name=\"hotel_book\">\n", false),
            ("<｜DSML｜parameter name=\"location\" string=\"true\">New York</｜DSML｜parameter>\n", false),
            ("<｜DSML｜parameter name=\"roomType\" string=\"true\">deluxe</｜DSML｜parameter>\n", false),
            ("<｜DSML｜parameter name=\"nights\" string=\"false\">2</｜DSML｜parameter>\n", false),
            ("<｜DSML｜parameter name=\"additional_services\" string=\"false\">[\"breakfast\"]</｜DSML｜parameter>\n", false),
            ("</｜DSML｜invoke>\n</｜DSML｜tool_calls>", false),
        ],
        "stop",
        true,
    )
    .await;

    let (st_b, resp_b) = post_json(addr_b, "/v1/chat/completions", &req_a).await;
    assert_eq!(st_b, 200);
    assert_eq!(resp_b["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        resp_b["choices"][0]["message"]["content"],
        "I'll book that for you now."
    );
    let tc_b = resp_b["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(tc_b.len(), 1);
    assert_eq!(tc_b[0]["function"]["name"], "hotel_book");
    let args_b: Value =
        serde_json::from_str(tc_b[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args_b,
        json!({
            "location": "New York",
            "roomType": "deluxe",
            "nights": 2,
            "additional_services": ["breakfast"]
        })
    );
    server_b.abort();
}

#[tokio::test]
async fn chat_completions_sse_streaming_parses_dsv4_dsml_and_preserves_plain_text() {
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "hotel_book",
            "description": "Book a hotel room",
            "parameters": {"type": "object"}
        }
    }]);

    // Case 1: Leading prose + DSML block split across mid-tag token boundaries (including thinking).
    let (addr_s1, server_s1) = spawn_scripted_server(
        vec![
            ("Let me think.", true),
            ("I'll book ", false),
            ("that for you now.", false),
            ("\n", false),
            ("\n<｜DSML｜", false),
            ("tool_calls>\n<｜DSML｜invoke name=\"hotel_book\">\n", false),
            ("<｜DSML｜parameter name=\"location\" string=\"true\">New York</｜DSML｜parameter>\n", false),
            ("<｜DSML｜parameter name=\"nights\" string=\"false\">2</｜DSML｜parameter>\n", false),
            ("</｜DSML｜invoke>\n<｜DSML｜invoke name=\"send_receipt\"></｜DSML｜invoke>\n", false),
            ("</｜DSML｜tool_calls>", false),
        ],
        "stop",
        true,
    )
    .await;

    let req_stream = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "Book New York"}],
        "tools": tools,
        "max_tokens": 64,
        "stream": true,
        "stream_options": {"include_usage": true},
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let (st, hdr, body) = post_json_raw(addr_s1, "/v1/chat/completions", &req_stream).await;
    assert_eq!(st, 200);
    assert!(hdr.to_ascii_lowercase().contains("text/event-stream"));
    assert!(body.ends_with("data: [DONE]\n\n"));

    let mut content_acc = String::new();
    let mut reasoning_acc = String::new();
    let mut stream_calls: Vec<Value> = Vec::new();
    let mut final_finish: Option<String> = None;

    for v in parse_sse_chunks(&body) {
        let Some(choice) = v["choices"].as_array().and_then(|a| a.first()) else {
            continue;
        };
        if let Some(s) = choice["delta"]["content"].as_str() {
            content_acc.push_str(s);
        }
        if let Some(s) = choice["delta"]["reasoning_content"].as_str() {
            reasoning_acc.push_str(s);
        }
        if let Some(arr) = choice["delta"]["tool_calls"].as_array() {
            stream_calls.extend(arr.iter().cloned());
        }
        if let Some(fin) = choice["finish_reason"].as_str() {
            final_finish = Some(fin.to_owned());
        }
    }

    assert_eq!(reasoning_acc, "Let me think.");
    assert_eq!(content_acc, "I'll book that for you now.");
    assert!(!content_acc.contains("DSML"));
    assert_eq!(final_finish.as_deref(), Some("tool_calls"));
    assert_eq!(stream_calls.len(), 2);
    assert_eq!(stream_calls[0]["index"], 0);
    assert_eq!(stream_calls[0]["type"], "function");
    assert_eq!(stream_calls[0]["function"]["name"], "hotel_book");
    let args0: Value =
        serde_json::from_str(stream_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args0, json!({"location": "New York", "nights": 2}));
    assert_eq!(stream_calls[1]["index"], 1);
    assert_eq!(stream_calls[1]["function"]["name"], "send_receipt");
    assert_eq!(stream_calls[1]["function"]["arguments"], "{}");
    server_s1.abort();

    // Case 2: Plain-text streaming WITH `tools` and tricky `\n\n` + trailing `<` -> zero dropped chars!
    let (addr_s2, server_s2) = spawn_scripted_server(
        vec![
            ("Paragraph one", false),
            ("\n\n", false),
            ("a < b and trailing <", false),
        ],
        "stop",
        true,
    )
    .await;
    let (st2, _, body2) = post_json_raw(addr_s2, "/v1/chat/completions", &req_stream).await;
    assert_eq!(st2, 200);
    let mut plain_acc = String::new();
    let mut plain_finish: Option<String> = None;
    let mut any_tool_calls = false;
    for v in parse_sse_chunks(&body2) {
        if let Some(choice) = v["choices"].as_array().and_then(|a| a.first()) {
            if let Some(s) = choice["delta"]["content"].as_str() {
                plain_acc.push_str(s);
            }
            if choice["delta"].get("tool_calls").is_some() {
                any_tool_calls = true;
            }
            if let Some(fin) = choice["finish_reason"].as_str() {
                plain_finish = Some(fin.to_owned());
            }
        }
    }
    assert_eq!(plain_acc, "Paragraph one\n\na < b and trailing <");
    assert!(!any_tool_calls);
    assert_eq!(plain_finish.as_deref(), Some("stop"));
    server_s2.abort();
}

#[test]
fn cli_max_verify_rows_flag() {
    let default_cli = parse_cli(&["--model-dir", "/tmp/fake-model"]);
    assert_eq!(default_cli.max_verify_rows, dsv4_model::DEFAULT_MAX_VERIFY_ROWS);
    let default_opts = default_cli.into_live_options().expect("default live options valid");
    assert_eq!(default_opts.max_verify_rows, 24);

    let edge_cli = parse_cli(&[
        "--model-dir",
        "/tmp/fake-model",
        "--max-num-seqs",
        "8",
        "--max-verify-rows",
        "24",
    ]);
    let edge_opts = edge_cli.into_live_options().expect("EdgeAgent live options valid");
    assert_eq!(edge_opts.engine_cfg.max_num_seqs, 8);
    assert_eq!(edge_opts.max_verify_rows, 24);

    let bad_verify_cli = parse_cli(&["--model-dir", "/tmp/fake-model", "--max-verify-rows", "0"]);
    assert!(bad_verify_cli.into_live_options().is_err());
}

#[test]
fn cli_coschedule_side_stream_and_max_num_seqs_default_on() {
    let default_cli = parse_cli(&["--model-dir", "/tmp/fake-model"]);
    assert_eq!(default_cli.max_num_seqs, 8, "--max-num-seqs must default to 8");
    assert!(
        !default_cli.no_coschedule_side_stream,
        "decode/verify side-stream co-scheduling must be enabled by default"
    );
    let default_opts = default_cli.into_live_options().unwrap();
    assert_eq!(default_opts.engine_cfg.max_num_seqs, 8);
    assert!(default_opts.coschedule_side_stream);
    assert_eq!(dsv4_model::DEFAULT_GREEN_CTX_SMS, 16);
    if std::env::var_os(dsv4_model::GREEN_CTX_SMS_ENV_VAR).is_none() {
        assert_eq!(default_opts.green_ctx_sms, 16);
    }

    let disabled_cli = parse_cli(&[
        "--model-dir",
        "/tmp/fake-model",
        "--no-coschedule-side-stream",
    ]);
    assert!(disabled_cli.no_coschedule_side_stream);
    let disabled_opts = disabled_cli.into_live_options().unwrap();
    assert!(!disabled_opts.coschedule_side_stream);
}

#[test]
fn cli_pm_qos_flags() {
    use dsv4_model::{PmQosGuard, PmQosStatus};

    let default_cli = parse_cli(&["--model-dir", "/tmp/fake-model"]);
    assert_eq!(default_cli.pm_qos_us, None);
    let default_opts = default_cli.into_live_options().unwrap();
    assert_eq!(default_opts.pm_qos_us, None);

    let disabled_cli = parse_cli(&["--model-dir", "/tmp/fake-model", "--pm-qos-us", "-1"]);
    assert_eq!(disabled_cli.pm_qos_us, Some(-1));
    let disabled_opts = disabled_cli.into_live_options().unwrap();
    assert_eq!(disabled_opts.pm_qos_us, Some(-1));
    let disabled_guard = PmQosGuard::from_env_or_cli(disabled_opts.pm_qos_us);
    assert_eq!(disabled_guard.status(), &PmQosStatus::Disabled);

    let explicit_cli = parse_cli(&["--model-dir", "/tmp/fake-model", "--pm-qos-us", "20"]);
    assert_eq!(explicit_cli.into_live_options().unwrap().pm_qos_us, Some(20));

    let zero_qos = parse_cli(&["--model-dir", "/tmp/fake-model", "--pm-qos-us", "0"]);
    assert_eq!(zero_qos.into_live_options().unwrap().pm_qos_us, Some(0));
}

#[tokio::test]
async fn cache_prompt_false_overrides_explicit_cache_salt_to_nocache() {
    let (addr, server) = spawn_test_server(vec![6, 1]).await;
    let long_prompt = "B".repeat(160); // > 2 full 64-token blocks

    // Even when `cache_salt` is provided, `cache_prompt: false` must isolate via `nocache-<req_id>`
    // so neither request hits the prefix cache or pollutes the explicit `cache_salt` namespace.
    let nocache_body = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": false,
        "cache_salt": "shared-s1",
        "cache_prompt": false
    });
    for _ in 0..2 {
        let (st, d) = post_json(addr, "/v1/chat/completions", &nocache_body).await;
        assert_eq!(st, 200);
        assert_eq!(d["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    }

    // Normal salted requests under `"shared-s1"` still cache and hit cleanly on Turn 2.
    let salted_body = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": false,
        "cache_salt": "shared-s1"
    });
    let (st3, d3) = post_json(addr, "/v1/chat/completions", &salted_body).await;
    assert_eq!(st3, 200);
    assert_eq!(d3["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (st4, d4) = post_json(addr, "/v1/chat/completions", &salted_body).await;
    assert_eq!(st4, 200);
    assert!(
        d4["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            >= 128
    );

    server.abort();
}

#[tokio::test]
async fn cli_default_bind_localhost_8000_and_randomizes_unseeded_requests() {
    // 1. Default bind address is `127.0.0.1:8000` and CLI `--max-model-len` defaults to `32_768`.
    assert_eq!(EngineConfig::default().bind_addr, "127.0.0.1:8000");
    assert_eq!(EngineConfig::default().served_model_id, "deepseek-v4-flash");
    let cli = parse_cli(&["--model-dir", "/tmp/fake-model"]);
    assert_eq!(cli.host, "127.0.0.1");
    assert_eq!(cli.port, 8000);
    assert_eq!(cli.max_model_len, 32_768);
    assert_eq!(cli.bind_addr(), "127.0.0.1:8000");
    let cfg = cli.into_engine_config().unwrap();
    assert_eq!(cfg.bind_addr, "127.0.0.1:8000");
    assert_eq!(cfg.max_model_len, 32_768);
    assert_eq!(cfg.served_model_id, "deepseek-v4-flash");

    // 2. Unseeded `/v1/chat/completions` requests receive distinct materialized seeds, while
    //    explicit `seed` is preserved verbatim.
    struct SeedRecorderRuntime {
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        tokenizer: MockTokenizer,
        recorded_seeds: Mutex<Vec<Option<u64>>>,
    }

    impl InferenceRuntime for SeedRecorderRuntime {
        fn model_config(&self) -> &ModelConfig {
            &self.model_cfg
        }
        fn engine_config(&self) -> &EngineConfig {
            &self.engine_cfg
        }
        fn metrics(&self) -> &Arc<MetricsRegistry> {
            &self.metrics
        }
        fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
            Some(&self.tokenizer)
        }
        fn encode_raw(&self, text: &str, add_special_tokens: bool) -> dsv4_core::Result<Vec<u32>> {
            self.tokenizer.encode_raw(text, add_special_tokens)
        }
        fn submit(
            &self,
            req: GenerateRequest,
        ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
            self.recorded_seeds.lock().unwrap().push(req.seed);
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = tx.send(Ok(TokenDelta {
                token_id: 7,
                text: "ok".to_owned(),
                is_thinking: false,
                finish_reason: Some("stop".to_owned()),
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: 0,
                completion_tokens: 1,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
            Ok(rx)
        }
    }

    let metrics = Arc::new(MetricsRegistry::new());
    let rt = Arc::new(SeedRecorderRuntime {
        model_cfg: sample_v4_flash_model_config(2),
        engine_cfg: EngineConfig::default(),
        metrics: Arc::clone(&metrics),
        tokenizer: MockTokenizer::new(),
        recorded_seeds: Mutex::new(Vec::new()),
    });
    let (addr, server) =
        spawn_runtime_server(Arc::clone(&rt) as Arc<dyn InferenceRuntime>, metrics, None).await;

    let unseeded = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 1.0,
        "stream": false
    });
    for _ in 0..2 {
        let (st, _, _) = post_json_raw(addr, "/v1/chat/completions", &unseeded).await;
        assert_eq!(st, 200);
    }
    let explicit = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "temperature": 1.0,
        "seed": 12345,
        "stream": false
    });
    let (st3, _, _) = post_json_raw(addr, "/v1/chat/completions", &explicit).await;
    assert_eq!(st3, 200);

    let seeds = rt.recorded_seeds.lock().unwrap().clone();
    assert_eq!(seeds.len(), 3);
    let s0 = seeds[0].expect("unseeded request 1 must get concrete seed");
    let s1 = seeds[1].expect("unseeded request 2 must get concrete seed");
    assert_ne!(s0, s1, "unseeded temperature>0 requests must receive distinct seeds");
    assert_eq!(seeds[2], Some(12345));

    server.abort();
}

#[test]
fn cli_draft_tokens_decoupled_from_spec_tokens_and_validated() {
    // 0. Default CLI (no `--draft-tokens`) boots adaptive K=7 (`RX=8`-exact) ON by default.
    let cli_default = parse_cli(&["--model-dir", "/models/dsv4"]);
    let opts_default = cli_default.into_live_options().unwrap();
    assert_eq!(opts_default.draft_tokens, None);
    assert_eq!(opts_default.confgate_fixed_cap, None);
    assert!(opts_default.engine_cfg.enable_depthgate);
    assert_eq!(
        dsv4_model::resolve_boot_num_spec_tokens_with_draft(
            opts_default.enable_spec,
            3,
            5,
            opts_default.draft_tokens,
            opts_default.confgate_fixed_cap,
        ),
        7
    );
    assert_eq!(
        opts_default.engine_cfg.decode_graph_sizes,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]
    );

    // 1. `--draft-tokens 5|7` leaves `confgate_fixed_cap == None` so adaptive `ConfGateMode::On` runs natively.
    let cli_k5 = parse_cli(&["--model-dir", "/models/dsv4", "--draft-tokens", "5"]);
    let opts_k5 = cli_k5.into_live_options().unwrap();
    assert_eq!(opts_k5.draft_tokens, Some(5));
    assert_eq!(
        dsv4_model::resolve_boot_num_spec_tokens_with_draft(
            opts_k5.enable_spec,
            3,
            5,
            opts_k5.draft_tokens,
            opts_k5.confgate_fixed_cap,
        ),
        5
    );

    let cli_k7_adaptive = parse_cli(&["--model-dir", "/models/dsv4", "--draft-tokens", "7"]);
    let opts_k7 = cli_k7_adaptive.into_live_options().unwrap();
    assert_eq!(opts_k7.draft_tokens, Some(7));
    assert_eq!(opts_k7.confgate_fixed_cap, None);
    assert!(opts_k7.engine_cfg.enable_depthgate);

    // 2. `--draft-tokens 7 --verify-cap 6` pins fixed cap 6 on a K=7 draft block (cycle-cost sweep).
    let cli_k7_cap6 = parse_cli(&[
        "--model-dir",
        "/models/dsv4",
        "--draft-tokens",
        "7",
        "--verify-cap",
        "6",
    ]);
    let opts_k7_cap6 = cli_k7_cap6.into_live_options().unwrap();
    assert_eq!(opts_k7_cap6.draft_tokens, Some(7));
    assert_eq!(opts_k7_cap6.confgate_fixed_cap, Some(6));

    // 3. Invalid `--draft-tokens` (`0`, `11`) and `verify-cap > draft-tokens` fail loudly.
    for bad_args in [
        vec!["--model-dir", "/models/dsv4", "--draft-tokens", "0"],
        vec!["--model-dir", "/models/dsv4", "--draft-tokens", "11"],
        vec![
            "--model-dir",
            "/models/dsv4",
            "--draft-tokens",
            "6",
            "--verify-cap",
            "7",
        ],
    ] {
        let cli = parse_cli(&bad_args);
        assert!(cli.into_live_options().is_err());
    }
}

#[test]
fn cli_wfmt_and_model_alias_and_v4_dsml_tool_calls() {
    let cli = parse_cli(&["--model", "/models/dsv4", "--wfmt", "/cache/wfmt.json"]);
    let opts = cli.into_live_options().unwrap();
    assert_eq!(opts.engine_cfg.model_dir, std::path::PathBuf::from("/models/dsv4"));
    assert_eq!(opts.wfmt_path, Some(std::path::PathBuf::from("/cache/wfmt.json")));

    let raw = "Sure.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read_file\">\n<｜DSML｜parameter name=\"path\" string=\"true\">foo.rs</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
    let (clean, calls) =
        parse_dsv4_dsml_tool_calls(raw, "v4").expect("v4 tool_calls should parse");
    assert_eq!(clean, "Sure.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "read_file");
    assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"foo.rs\"}");
}

#[tokio::test]
async fn streaming_return_token_ids_emits_choice_token_ids() {
    let (addr, server) = spawn_test_server(vec![10, 11, 12]).await;
    let body = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
        "stream": true,
        "return_token_ids": true,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, _, raw) = post_json_raw(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200);

    let mut content_chunks = 0usize;
    let mut token_id_chunks = 0usize;
    for chunk in parse_sse_chunks(&raw) {
        if let Some(choice) = chunk["choices"].as_array().and_then(|a| a.first()) {
            let has_text = choice["delta"].get("content").is_some()
                || choice["delta"].get("reasoning_content").is_some();
            if has_text {
                content_chunks += 1;
                if let Some(ids) = choice.get("token_ids").and_then(Value::as_array) {
                    if !ids.is_empty() {
                        token_id_chunks += 1;
                    }
                }
            }
        }
    }
    assert!(content_chunks > 0);
    assert_eq!(token_id_chunks, content_chunks);
    server.abort();
}

#[tokio::test]
async fn streaming_min_tokens_suppresses_eos_for_exact_length() {
    // Token 1 is EOS; with min_tokens == max_tokens == 3, EOS logits must be masked so
    // non-EOS tokens are emitted for all 3 positions.
    let (addr, server) = spawn_test_server(vec![1, 10, 11, 12]).await;
    let body = json!({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "min_tokens": 3,
        "max_tokens": 3,
        "stream": true,
        "return_token_ids": true,
        "stream_options": {"include_usage": true},
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, _, raw) = post_json_raw(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200);

    let mut emitted_ids = Vec::new();
    for chunk in parse_sse_chunks(&raw) {
        if let Some(choice) = chunk["choices"].as_array().and_then(|a| a.first()) {
            if let Some(ids) = choice.get("token_ids").and_then(Value::as_array) {
                for id in ids {
                    if let Some(n) = id.as_u64() {
                        emitted_ids.push(n);
                    }
                }
            }
        }
    }
    assert_eq!(emitted_ids.len(), 3);
    assert!(!emitted_ids.contains(&1));
    server.abort();
}

#[tokio::test]
async fn health_endpoint_reflects_runtime_readiness_and_shutdown() {
    use dsv4_model::mock::{
        MockAttentionKernels, MockComm, MockCudaGraphOps, MockExl3Kernels, MockLogitsModel,
    };
    use dsv4_model::pipeline::Dsv4Pipeline;
    use dsv4_model::runtime::Dsv4Engine;
    use dsv4_model::scheduler::{Scheduler, SchedulerConfig};
    use dsv4_model::tp::{LocalTpChannel, TpControlChannel};
    use dsv4_model::weights::ModelWeights;
    use dsv4_model::{
        ConfGateConfig, CudaGraphRunner, DsparkDrafter, Dsv4Runtime, KvCacheManager, ScratchArena,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    // 1. Router with `runtime: None` -> 503 unavailable.
    let none_state = ServerState {
        model_id: "deepseek-v4-flash".to_owned(),
        max_model_len: 32_768,
        metrics: Arc::new(MetricsRegistry::new()),
        runtime: None,
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_none = listener.local_addr().unwrap();
    let srv_none = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(none_state)).await;
    });
    let (st, _, body) = http_raw(addr_none, "GET", "/health", None).await;
    assert_eq!(st, 503);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["status"], "unavailable");
    srv_none.abort();

    // 2. Mock runtime toggling `is_ready()` from `true` -> `false`.
    struct ToggleReadyRuntime {
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        ready: Arc<AtomicBool>,
    }
    impl InferenceRuntime for ToggleReadyRuntime {
        fn model_config(&self) -> &ModelConfig {
            &self.model_cfg
        }
        fn engine_config(&self) -> &EngineConfig {
            &self.engine_cfg
        }
        fn metrics(&self) -> &Arc<MetricsRegistry> {
            &self.metrics
        }
        fn submit(
            &self,
            _req: GenerateRequest,
        ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
            unreachable!()
        }
        fn is_ready(&self) -> bool {
            self.ready.load(Ordering::Acquire)
        }
    }

    let ready_flag = Arc::new(AtomicBool::new(true));
    let toggle_metrics = Arc::new(MetricsRegistry::new());
    let toggle_rt = Arc::new(ToggleReadyRuntime {
        model_cfg: sample_v4_flash_model_config(2),
        engine_cfg: EngineConfig::default(),
        metrics: Arc::clone(&toggle_metrics),
        ready: Arc::clone(&ready_flag),
    });
    let (addr_tog, srv_tog) =
        spawn_runtime_server(toggle_rt as Arc<dyn InferenceRuntime>, toggle_metrics, None).await;

    let (st_ok, _, body_ok) = http_raw(addr_tog, "GET", "/health", None).await;
    assert_eq!(st_ok, 200);
    assert_eq!(serde_json::from_str::<Value>(&body_ok).unwrap()["status"], "ok");

    ready_flag.store(false, Ordering::Release);
    let (st_down, _, body_down) = http_raw(addr_tog, "GET", "/health", None).await;
    assert_eq!(st_down, 503);
    assert_eq!(serde_json::from_str::<Value>(&body_down).unwrap()["status"], "unavailable");
    srv_tog.abort();

    // 3. `Dsv4Runtime::try_start` + `shutdown()` flips `is_ready()` and `/health` from 200 -> 503.
    let model_cfg = sample_v4_flash_model_config(2);
    let engine_cfg = EngineConfig {
        kv_cache_budget_bytes: 512 * 1024 * 1024,
        ..EngineConfig::default()
    };
    let metrics = Arc::new(MetricsRegistry::new());
    let weights = Arc::new(ModelWeights::synthetic_for_config(&model_cfg, 1).unwrap());
    let sched_cfg = SchedulerConfig::from_engine_config(&engine_cfg, 0);
    let arena = ScratchArena::plan(
        &model_cfg,
        &engine_cfg,
        sched_cfg.prefill_chunk_size,
        5,
        dsv4_core::DevicePtr(0x2000_0000),
    )
    .unwrap();
    let graph_runner = CudaGraphRunner::new(Arc::new(MockCudaGraphOps::default()), &engine_cfg, true);
    let pipeline = Dsv4Pipeline::new(
        model_cfg.clone(),
        engine_cfg.clone(),
        weights,
        arena,
        Arc::new(MockExl3Kernels::default()),
        Arc::new(MockAttentionKernels::default()),
        Arc::new(MockComm::new(1, 0)),
        graph_runner,
    )
    .unwrap();
    let kv_cache = KvCacheManager::from_configs(&model_cfg, &engine_cfg).unwrap();
    let scheduler = Scheduler::new(sched_cfg, kv_cache, Arc::clone(&metrics));
    let engine = Dsv4Engine::new(
        pipeline,
        None::<DsparkDrafter>,
        scheduler,
        Arc::new(LocalTpChannel) as Arc<dyn TpControlChannel>,
        Arc::new(MockTokenizer::new()) as Arc<dyn ChatTokenizer>,
        Arc::new(MockLogitsModel::new(model_cfg.vocab_size, vec![6, 1])),
        Arc::clone(&metrics),
    );
    let dsv4_rt = Arc::new(Dsv4Runtime::try_start(engine, 64).unwrap());
    assert!(dsv4_rt.is_ready());
    let _ = ConfGateConfig::default_v4_flash;

    let (addr_live, srv_live) = spawn_runtime_server(
        Arc::clone(&dsv4_rt) as Arc<dyn InferenceRuntime>,
        metrics,
        None,
    )
    .await;
    let (st_live_ok, _, _) = http_raw(addr_live, "GET", "/health", None).await;
    assert_eq!(st_live_ok, 200);

    dsv4_rt.shutdown();
    assert!(!dsv4_rt.is_ready());
    let (st_live_down, _, body_live_down) = http_raw(addr_live, "GET", "/health", None).await;
    assert_eq!(st_live_down, 503);
    assert_eq!(
        serde_json::from_str::<Value>(&body_live_down).unwrap()["status"],
        "unavailable"
    );
    srv_live.abort();
}

#[tokio::test]
async fn model_id_validation_across_all_endpoints_and_served_model_echo() {
    let (addr, server) = spawn_test_server(vec![7, 1]).await;

    // 1. Mismatched `model` returns 404 on /v1/chat/completions (non-stream & stream),
    //    /v1/completions, and /tokenize.
    for bad_model in ["wrong-model", ""] {
        let chat_req = json!({
            "model": bad_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": false
        });
        let (st, body) = post_json(addr, "/v1/chat/completions", &chat_req).await;
        assert_eq!(st, 404, "non-stream chat bad_model={bad_model:?}");
        assert_eq!(body["error"]["code"], 404);

        let chat_stream = json!({
            "model": bad_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": true
        });
        let (st_s, _, _) = post_json_raw(addr, "/v1/chat/completions", &chat_stream).await;
        assert_eq!(st_s, 404, "stream chat bad_model={bad_model:?}");

        let comp_req = json!({
            "model": bad_model,
            "prompt": "hi",
            "max_tokens": 4
        });
        let (st_c, _) = post_json(addr, "/v1/completions", &comp_req).await;
        assert_eq!(st_c, 404, "completions bad_model={bad_model:?}");

        let tok_req = json!({
            "model": bad_model,
            "prompt": "hi"
        });
        let (st_t, _) = post_json(addr, "/tokenize", &tok_req).await;
        assert_eq!(st_t, 404, "tokenize bad_model={bad_model:?}");
    }

    // Non-string `model` on /tokenize returns 400.
    let (st_tok_bad, _) = post_json(addr, "/tokenize", &json!({"model": 123, "prompt": "hi"})).await;
    assert_eq!(st_tok_bad, 400);

    // 2. Omitted or matching `model` succeeds and always echoes `state.model_id`.
    let (st_chat, chat_resp) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": false,
            "chat_template_kwargs": {"enable_thinking": false}
        }),
    )
    .await;
    assert_eq!(st_chat, 200);
    assert_eq!(chat_resp["model"], "deepseek-v4-flash");

    let (st_sse, _, sse_raw) = post_json_raw(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": true,
            "chat_template_kwargs": {"enable_thinking": false}
        }),
    )
    .await;
    assert_eq!(st_sse, 200);
    for chunk in parse_sse_chunks(&sse_raw) {
        assert_eq!(chunk["model"], "deepseek-v4-flash");
    }

    let (st_comp, comp_resp) = post_json(
        addr,
        "/v1/completions",
        &json!({
            "prompt": "hi",
            "max_tokens": 4
        }),
    )
    .await;
    assert_eq!(st_comp, 200);
    assert_eq!(comp_resp["model"], "deepseek-v4-flash");

    server.abort();
}

#[tokio::test]
async fn min_new_tokens_alias_and_unsupported_sampling_fields_contract() {
    struct RequestRecorderRuntime {
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        tokenizer: MockTokenizer,
        recorded: Mutex<Vec<GenerateRequest>>,
    }

    impl InferenceRuntime for RequestRecorderRuntime {
        fn model_config(&self) -> &ModelConfig {
            &self.model_cfg
        }
        fn engine_config(&self) -> &EngineConfig {
            &self.engine_cfg
        }
        fn metrics(&self) -> &Arc<MetricsRegistry> {
            &self.metrics
        }
        fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
            Some(&self.tokenizer)
        }
        fn encode_raw(&self, text: &str, add_special_tokens: bool) -> dsv4_core::Result<Vec<u32>> {
            self.tokenizer.encode_raw(text, add_special_tokens)
        }
        fn submit(
            &self,
            req: GenerateRequest,
        ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
            let prompt_tokens = req.prompt_tokens.len();
            self.recorded.lock().unwrap().push(req);
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = tx.send(Ok(TokenDelta {
                token_id: 7,
                text: "ok".to_owned(),
                is_thinking: false,
                finish_reason: Some("stop".to_owned()),
                prompt_tokens,
                cached_tokens: 0,
                completion_tokens: 1,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
            Ok(rx)
        }
    }

    let metrics = Arc::new(MetricsRegistry::new());
    let rt = Arc::new(RequestRecorderRuntime {
        model_cfg: sample_v4_flash_model_config(2),
        engine_cfg: EngineConfig::default(),
        metrics: Arc::clone(&metrics),
        tokenizer: MockTokenizer::new(),
        recorded: Mutex::new(Vec::new()),
    });
    let (addr, server) =
        spawn_runtime_server(Arc::clone(&rt) as Arc<dyn InferenceRuntime>, metrics, None).await;

    // `min_new_tokens` aliases `min_tokens` on both endpoints.
    let (st1, _) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "min_new_tokens": 5,
            "max_tokens": 10,
            "stream": false
        }),
    )
    .await;
    assert_eq!(st1, 200);

    let (st2, _) = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": "deepseek-v4-flash",
            "prompt": "hi",
            "min_new_tokens": 6,
            "max_tokens": 12
        }),
    )
    .await;
    assert_eq!(st2, 200);

    {
        let recs = rt.recorded.lock().unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].min_tokens, 5);
        assert_eq!(recs[1].min_tokens, 6);
    }

    // Conflicting `min_tokens` and `min_new_tokens` -> 400.
    let (st_conflict_chat, _) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "min_tokens": 3,
            "min_new_tokens": 5,
            "max_tokens": 10
        }),
    )
    .await;
    assert_eq!(st_conflict_chat, 400);
    let (st_conflict_comp, _) = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": "deepseek-v4-flash",
            "prompt": "hi",
            "min_tokens": 3,
            "min_new_tokens": 5,
            "max_tokens": 10
        }),
    )
    .await;
    assert_eq!(st_conflict_comp, 400);

    // Unsupported rejections and accepted no-ops across /v1/chat/completions & /v1/completions.
    for (endpoint, base) in [
        (
            "/v1/chat/completions",
            json!({"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
        ),
        (
            "/v1/completions",
            json!({"model": "deepseek-v4-flash", "prompt": "hi", "max_tokens": 4}),
        ),
    ] {
        for bad_patch in [
            json!({"top_p": 0.75}),
            json!({"stop": ["END"]}),
            json!({"stop": "END"}),
            json!({"n": 2}),
        ] {
            let mut body = base.clone();
            for (k, v) in bad_patch.as_object().unwrap() {
                body[k] = v.clone();
            }
            let (st, _) = post_json(addr, endpoint, &body).await;
            assert_eq!(st, 400, "{endpoint} should reject {bad_patch}");
        }

        for ok_patch in [
            json!({"top_p": 1.0, "n": 1, "stop": []}),
            json!({"stop": null}),
        ] {
            let mut body = base.clone();
            for (k, v) in ok_patch.as_object().unwrap() {
                body[k] = v.clone();
            }
            let (st, _) = post_json(addr, endpoint, &body).await;
            assert_eq!(st, 200, "{endpoint} should accept {ok_patch}");
        }
    }

    // `/v1/completions` rejects `stream: true` with 400.
    let (st_comp_stream, _) = post_json(
        addr,
        "/v1/completions",
        &json!({
            "model": "deepseek-v4-flash",
            "prompt": "hi",
            "max_tokens": 4,
            "stream": true
        }),
    )
    .await;
    assert_eq!(st_comp_stream, 400);

    // `/v1/chat/completions` rejects `response_format != {"type":"text"}` and forced `tool_choice`.
    for bad_chat in [
        json!({"response_format": {"type": "json_object"}}),
        json!({"tool_choice": "required"}),
        json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
    ] {
        let mut body = json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4
        });
        for (k, v) in bad_chat.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (st, _) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(st, 400, "chat should reject {bad_chat}");
    }
    for ok_chat in [
        json!({"response_format": {"type": "text"}, "tool_choice": "auto"}),
        json!({"tool_choice": "none"}),
    ] {
        let mut body = json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4
        });
        for (k, v) in ok_chat.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (st, _) = post_json(addr, "/v1/chat/completions", &body).await;
        assert_eq!(st, 200, "chat should accept {ok_chat}");
    }

    server.abort();
}

async fn spawn_prompt_recording_server() -> (SocketAddr, Arc<Mutex<Vec<String>>>, tokio::task::JoinHandle<()>) {
    use dsv4_loader::{render_dsv4_chat_prompt, ChatFormatOptions, ReasoningEffort};

    struct PromptRecordingTokenizer {
        inner: MockTokenizer,
        prompts: Arc<Mutex<Vec<String>>>,
    }

    impl ChatTokenizer for PromptRecordingTokenizer {
        fn encode_chat(
            &self,
            messages_json: &[Value],
            enable_thinking: bool,
            add_generation_prompt: bool,
        ) -> dsv4_core::Result<Vec<u32>> {
            self.encode_chat_with_effort(messages_json, enable_thinking, None, add_generation_prompt)
        }

        fn encode_chat_with_effort(
            &self,
            messages_json: &[Value],
            enable_thinking: bool,
            reasoning_effort: Option<ReasoningEffort>,
            add_generation_prompt: bool,
        ) -> dsv4_core::Result<Vec<u32>> {
            let rendered = render_dsv4_chat_prompt(
                messages_json,
                &ChatFormatOptions {
                    enable_thinking,
                    reasoning_effort,
                    add_generation_prompt,
                    ..Default::default()
                },
            )?;
            self.prompts.lock().unwrap().push(rendered);
            Ok(vec![0, 6, 7])
        }

        fn decode_tokens(&self, tokens: &[u32]) -> dsv4_core::Result<String> {
            self.inner.decode_tokens(tokens)
        }

        fn encode_raw(&self, text: &str, add_special_tokens: bool) -> dsv4_core::Result<Vec<u32>> {
            self.inner.encode_raw(text, add_special_tokens)
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn eos_token_id(&self) -> u32 {
            self.inner.eos_token_id()
        }
    }

    struct RecordingRuntime {
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        tok: PromptRecordingTokenizer,
    }

    impl InferenceRuntime for RecordingRuntime {
        fn model_config(&self) -> &ModelConfig {
            &self.model_cfg
        }
        fn engine_config(&self) -> &EngineConfig {
            &self.engine_cfg
        }
        fn metrics(&self) -> &Arc<MetricsRegistry> {
            &self.metrics
        }
        fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
            Some(&self.tok)
        }
        fn submit(
            &self,
            req: GenerateRequest,
        ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = tx.send(Ok(TokenDelta {
                token_id: 7,
                text: "ok".to_owned(),
                is_thinking: false,
                finish_reason: Some("stop".to_owned()),
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: 0,
                completion_tokens: 1,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
            Ok(rx)
        }
    }

    let prompts = Arc::new(Mutex::new(Vec::new()));
    let metrics = Arc::new(MetricsRegistry::new());
    let rt = Arc::new(RecordingRuntime {
        model_cfg: sample_v4_flash_model_config(2),
        engine_cfg: EngineConfig::default(),
        metrics: Arc::clone(&metrics),
        tok: PromptRecordingTokenizer {
            inner: MockTokenizer::new(),
            prompts: Arc::clone(&prompts),
        },
    });
    let (addr, server) =
        spawn_runtime_server(Arc::clone(&rt) as Arc<dyn InferenceRuntime>, metrics, None).await;
    (addr, prompts, server)
}

async fn assert_chat_and_tokenize_prompt_parity(
    addr: SocketAddr,
    prompts: &Mutex<Vec<String>>,
    label: &str,
    body_raw: &str,
    expected: &str,
) {
    prompts.lock().unwrap().clear();
    let (st_chat, _, chat_resp) =
        http_raw(addr, "POST", "/v1/chat/completions", Some(body_raw)).await;
    assert_eq!(st_chat, 200, "{label} chat status: {chat_resp}");
    let (st_tok, _, tok_resp) = http_raw(addr, "POST", "/tokenize", Some(body_raw)).await;
    assert_eq!(st_tok, 200, "{label} tokenize status: {tok_resp}");
    let captured = prompts.lock().unwrap().clone();
    assert_eq!(captured.len(), 2, "{label} should capture both endpoints");
    assert_eq!(captured[0], expected, "{label} chat mismatch");
    assert_eq!(captured[1], expected, "{label} tokenize mismatch");
    assert_eq!(captured[0], captured[1], "{label} chat != tokenize");
}

#[tokio::test]
async fn http_developer_role_reasoning_effort_and_tool_schema_key_order() {
    use dsv4_loader::{
        BOS_TOKEN, REASONING_EFFORT_HIGH, REASONING_EFFORT_MAX, SYSTEM_SP_TOKEN, USER_SP_TOKEN,
    };

    let (addr, prompts, server) = spawn_prompt_recording_server().await;

    // 1. `developer` role + `reasoning_effort: "high"` vs `"max"` over HTTP.
    for effort in ["high", "max"] {
        let req = json!({
            "model": "deepseek-v4-flash",
            "messages": [{"role": "developer", "content": "Dev instruction"}],
            "reasoning_effort": effort,
            "max_tokens": 4,
            "stream": false
        });
        let (st_chat, _) = post_json(addr, "/v1/chat/completions", &req).await;
        assert_eq!(st_chat, 200);
        let (st_tok, _) = post_json(addr, "/tokenize", &req).await;
        assert_eq!(st_tok, 200);
    }

    {
        let captured = prompts.lock().unwrap();
        assert_eq!(captured.len(), 4);
        assert!(captured[0].starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}Dev instruction")));
        assert!(!captured[0].contains(SYSTEM_SP_TOKEN));
        assert_eq!(captured[0], captured[1]);
        assert!(captured[2].starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Dev instruction")));
        assert!(!captured[2].contains(SYSTEM_SP_TOKEN));
        assert_eq!(captured[2], captured[3]);
    }
    prompts.lock().unwrap().clear();

    // 2. End-to-end tool-schema JSON key order preservation on /tokenize & /v1/chat/completions
    //    via `serde_json/preserve_order`.
    let fixture1_raw = include_str!("../../dsv4-loader/tests/fixtures/test_input_1.json");
    let fixture1_expected = include_str!("../../dsv4-loader/tests/fixtures/test_output_1.txt");
    let tok_body1 = fixture1_raw
        .trim_start()
        .replacen('{', "{\"enable_thinking\": true, \"add_generation_prompt\": false,", 1);
    let (st_f1, _, _) = http_raw(addr, "POST", "/tokenize", Some(&tok_body1)).await;
    assert_eq!(st_f1, 200);

    let fixture3_raw = include_str!("../../dsv4-loader/tests/fixtures/test_input_3.json");
    let fixture3_expected = include_str!("../../dsv4-loader/tests/fixtures/test_output_3.txt");
    let tok_body3 = format!(
        "{{\"messages\": {fixture3_raw}, \"enable_thinking\": true, \"add_generation_prompt\": false}}"
    );
    let (st_f3_tok, _, _) = http_raw(addr, "POST", "/tokenize", Some(&tok_body3)).await;
    assert_eq!(st_f3_tok, 200);

    let chat_body3 = format!(
        "{{\"model\": \"deepseek-v4-flash\", \"messages\": {fixture3_raw}, \"enable_thinking\": true, \"max_tokens\": 4, \"stream\": false}}"
    );
    let (st_f3_chat, _, _) = http_raw(addr, "POST", "/v1/chat/completions", Some(&chat_body3)).await;
    assert_eq!(st_f3_chat, 200);

    let captured = prompts.lock().unwrap();
    assert_eq!(captured[0], fixture1_expected);
    assert_eq!(captured[1], fixture3_expected);
    // Notice `test_input_3.json` preserves `id, cursor, loc, num_lines, view_source` order on /v1/chat/completions too.
    assert!(captured[2].contains(
        r#""properties": {"id": {"description": "ID or URL", "anyOf": [{"type": "integer"}, {"type": "string"}], "default": -1}, "cursor": {"type": "integer", "description": "", "default": -1}, "loc": {"type": "integer", "description": "Start line", "default": -1}, "num_lines": {"type": "integer", "description": "", "default": -1}, "view_source": {"type": "boolean", "description": "", "default": false}}"#
    ));

    server.abort();
}

#[tokio::test]
async fn rejects_unsupported_penalties_logit_bias_and_completion_options_with_zero_submissions() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SubmissionCountingRuntime {
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        tokenizer: MockTokenizer,
        submissions: Arc<AtomicUsize>,
    }

    impl InferenceRuntime for SubmissionCountingRuntime {
        fn model_config(&self) -> &ModelConfig {
            &self.model_cfg
        }
        fn engine_config(&self) -> &EngineConfig {
            &self.engine_cfg
        }
        fn metrics(&self) -> &Arc<MetricsRegistry> {
            &self.metrics
        }
        fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
            Some(&self.tokenizer)
        }
        fn encode_raw(&self, text: &str, add_special_tokens: bool) -> dsv4_core::Result<Vec<u32>> {
            self.tokenizer.encode_raw(text, add_special_tokens)
        }
        fn submit(
            &self,
            req: GenerateRequest,
        ) -> dsv4_core::Result<mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>> {
            self.submissions.fetch_add(1, Ordering::SeqCst);
            let (tx, rx) = mpsc::unbounded_channel();
            let _ = tx.send(Ok(TokenDelta {
                token_id: 7,
                text: "ok".to_owned(),
                is_thinking: false,
                finish_reason: Some("stop".to_owned()),
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: 0,
                completion_tokens: 1,
                logprob: None,
                top_logprobs: Vec::new(),
                prompt_logprobs: None,
            }));
            Ok(rx)
        }
    }

    let submissions = Arc::new(AtomicUsize::new(0));
    let metrics = Arc::new(MetricsRegistry::new());
    let rt = Arc::new(SubmissionCountingRuntime {
        model_cfg: sample_v4_flash_model_config(2),
        engine_cfg: EngineConfig::default(),
        metrics: Arc::clone(&metrics),
        tokenizer: MockTokenizer::new(),
        submissions: Arc::clone(&submissions),
    });
    let (addr, server) =
        spawn_runtime_server(Arc::clone(&rt) as Arc<dyn InferenceRuntime>, metrics, None).await;

    let merge_patch = |base: &Value, patch: &Value| {
        let mut body = base.clone();
        for (k, v) in patch.as_object().unwrap() {
            body[k] = v.clone();
        }
        body
    };

    let bad_patches = [
        json!({"frequency_penalty": 0.5}),
        json!({"frequency_penalty": -0.5}),
        json!({"presence_penalty": 0.7}),
        json!({"presence_penalty": -0.7}),
        json!({"logit_bias": {"1": 2}}),
        json!({"logit_bias": {"1": 0}}),
        json!({"logit_bias": [1]}),
        json!({"response_format": {"type": "json_object"}}),
        json!({"tool_choice": "required"}),
        json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}),
    ];

    let ok_patches = [
        json!({"frequency_penalty": 0}),
        json!({"frequency_penalty": 0.0}),
        json!({"frequency_penalty": null}),
        json!({"presence_penalty": 0}),
        json!({"presence_penalty": 0.0}),
        json!({"presence_penalty": null}),
        json!({"logit_bias": {}}),
        json!({"logit_bias": null}),
        json!({"response_format": {"type": "text"}}),
        json!({"response_format": null}),
        json!({"tool_choice": null}),
        json!({"tool_choice": "auto"}),
        json!({"tool_choice": "none"}),
        json!({
            "frequency_penalty": 0.0,
            "presence_penalty": 0,
            "logit_bias": {},
            "response_format": {"type": "text"},
            "tool_choice": "none"
        }),
    ];

    let endpoints = [
        (
            "/v1/chat/completions",
            json!({
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": false
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": true
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model": "deepseek-v4-flash",
                "prompt": "hi",
                "max_tokens": 4
            }),
        ),
    ];

    for (endpoint, base) in &endpoints {
        for patch in &bad_patches {
            let before = submissions.load(Ordering::SeqCst);
            let body = merge_patch(base, patch);
            let (st, resp) = post_json(addr, endpoint, &body).await;
            assert_eq!(st, 400, "{endpoint} (base={base}) should reject {patch}: {resp}");
            assert_eq!(resp["error"]["code"], 400);
            assert_eq!(
                submissions.load(Ordering::SeqCst),
                before,
                "{endpoint} must not submit on rejected {patch}"
            );
        }
    }

    // `/v1/completions` with `stream: true` also rejects with 400 and zero submissions.
    {
        let before = submissions.load(Ordering::SeqCst);
        let (st, resp) = post_json(
            addr,
            "/v1/completions",
            &json!({
                "model": "deepseek-v4-flash",
                "prompt": "hi",
                "max_tokens": 4,
                "stream": true
            }),
        )
        .await;
        assert_eq!(st, 400);
        assert_eq!(resp["error"]["code"], 400);
        assert_eq!(submissions.load(Ordering::SeqCst), before);
    }
    assert_eq!(
        submissions.load(Ordering::SeqCst),
        0,
        "all rejected requests combined must yield zero engine submissions"
    );

    let mut expected_submissions = 0usize;
    for (endpoint, base) in &endpoints {
        for patch in &ok_patches {
            let body = merge_patch(base, patch);
            let (st, _, raw) = post_json_raw(addr, endpoint, &body).await;
            assert_eq!(st, 200, "{endpoint} (base={base}) should accept {patch}: {raw}");
            expected_submissions += 1;
            assert_eq!(submissions.load(Ordering::SeqCst), expected_submissions);
        }
    }

    server.abort();
}

#[tokio::test]
async fn http_effort_null_precedence_and_template_edge_cases_parity() {
    use dsv4_loader::{
        ASSISTANT_SP_TOKEN, BOS_TOKEN, EOS_TOKEN, REASONING_EFFORT_HIGH, REASONING_EFFORT_MAX,
        SYSTEM_SP_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN, USER_SP_TOKEN,
    };

    let (addr, prompts, server) = spawn_prompt_recording_server().await;

    // 1. Explicit top-level `reasoning_effort: null` falls back to nested `chat_template_kwargs.reasoning_effort: "max"`.
    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "null top-level reasoning_effort + nested max (enable_thinking omitted)",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "Count three."}], "reasoning_effort": null, "chat_template_kwargs": {"reasoning_effort": "max"}, "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
    )
    .await;

    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "null top-level reasoning_effort + nested max (enable_thinking=true)",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "Count three."}], "enable_thinking": true, "reasoning_effort": null, "chat_template_kwargs": {"reasoning_effort": "max"}, "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{REASONING_EFFORT_MAX}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
    )
    .await;

    // Invalid non-null reasoning_effort values still return HTTP 400 on both endpoints.
    for bad_body in [
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "bogus", "max_tokens": 4}"#,
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": null, "chat_template_kwargs": {"reasoning_effort": "bogus"}, "max_tokens": 4}"#,
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "enable_thinking": false, "reasoning_effort": "bogus", "max_tokens": 4}"#,
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": 101, "max_tokens": 4}"#,
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": [1], "max_tokens": 4}"#,
    ] {
        let (st_chat, _, _) = http_raw(addr, "POST", "/v1/chat/completions", Some(bad_body)).await;
        assert_eq!(st_chat, 400, "chat must 400 on {bad_body}");
        let (st_tok, _, _) = http_raw(addr, "POST", "/tokenize", Some(bad_body)).await;
        assert_eq!(st_tok, 400, "tokenize must 400 on {bad_body}");
    }

    // 2. Preceding `developer` turn: dropped in thinking mode without tools, kept with tools, kept in chat mode.
    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "preceding developer without tools in thinking mode",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "developer", "content": "Answer briefly."}, {"role": "user", "content": "Count three."}], "enable_thinking": true, "reasoning_effort": "high", "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
    )
    .await;

    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "preceding developer in chat mode",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "developer", "content": "Answer briefly."}, {"role": "user", "content": "Count three."}], "enable_thinking": false, "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"),
    )
    .await;

    let dev_tools_body = r#"{"model": "deepseek-v4-flash", "messages": [{"role": "developer", "content": "Answer briefly."}, {"role": "user", "content": "Count three."}], "tools": [{"type": "function", "function": {"name": "measure", "description": "Return a length.", "parameters": {"type": "object", "properties": {"length": {"type": "number"}}}}}], "enable_thinking": true, "reasoning_effort": "high", "max_tokens": 4, "stream": false}"#;
    prompts.lock().unwrap().clear();
    let (st_dt_chat, _, _) =
        http_raw(addr, "POST", "/v1/chat/completions", Some(dev_tools_body)).await;
    assert_eq!(st_dt_chat, 200);
    let (st_dt_tok, _, _) = http_raw(addr, "POST", "/tokenize", Some(dev_tools_body)).await;
    assert_eq!(st_dt_tok, 200);
    {
        let captured = prompts.lock().unwrap();
        assert_eq!(captured[0], captured[1]);
        assert!(captured[0].starts_with(&format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}")));
        assert!(captured[0].contains(&format!(
            "{USER_SP_TOKEN}Answer briefly.{USER_SP_TOKEN}Count three.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
        )));
    }

    // 3. Mid-conversation `system` turn `[user, assistant, system, user]` in thinking and chat modes.
    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "mid-conversation system turn in thinking mode",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "First."}, {"role": "assistant", "reasoning_content": "old thought", "content": "Reply."}, {"role": "system", "content": "Mid-turn rule."}, {"role": "user", "content": "Second."}], "enable_thinking": true, "reasoning_effort": "high", "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{REASONING_EFFORT_HIGH}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
    )
    .await;

    assert_chat_and_tokenize_prompt_parity(
        addr,
        &prompts,
        "mid-conversation system turn in chat mode",
        r#"{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "First."}, {"role": "assistant", "reasoning_content": "old thought", "content": "Reply."}, {"role": "system", "content": "Mid-turn rule."}, {"role": "user", "content": "Second."}], "enable_thinking": false, "max_tokens": 4, "stream": false}"#,
        &format!("{BOS_TOKEN}{USER_SP_TOKEN}First.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Reply.{EOS_TOKEN}Mid-turn rule.{USER_SP_TOKEN}Second.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"),
    )
    .await;
    assert!(!prompts.lock().unwrap()[0].contains(SYSTEM_SP_TOKEN));

    // 4. Tool schema with `minimum: 1e-6`, `1e-7`, `1e20`, `0.25`.
    for (raw_val, expected_val) in [
        ("1e-6", "1e-06"),
        ("1e-7", "1e-07"),
        ("1e20", "1e+20"),
        ("0.25", "0.25"),
    ] {
        let body = format!(
            r#"{{"model": "deepseek-v4-flash", "messages": [{{"role": "user", "content": "Count three."}}], "tools": [{{"type": "function", "function": {{"name": "measure", "description": "Return a length.", "parameters": {{"type": "object", "properties": {{"length": {{"type": "number", "minimum": {raw_val}}}}}}}}}}}], "enable_thinking": false, "max_tokens": 4, "stream": false}}"#
        );
        prompts.lock().unwrap().clear();
        let (st_c, _, _) = http_raw(addr, "POST", "/v1/chat/completions", Some(&body)).await;
        assert_eq!(st_c, 200);
        let (st_t, _, _) = http_raw(addr, "POST", "/tokenize", Some(&body)).await;
        assert_eq!(st_t, 200);
        let captured = prompts.lock().unwrap();
        assert_eq!(captured[0], captured[1], "minimum {raw_val} chat != tokenize");
        let expected_snippet = format!(r#""minimum": {expected_val}"#);
        assert!(
            captured[0].contains(&expected_snippet),
            "minimum {raw_val} expected {expected_snippet} in:\n{}",
            captured[0]
        );
    }

    server.abort();
}
