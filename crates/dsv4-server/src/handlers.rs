// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::chat::{
    format_prompt_logprobs_json, format_usage_json, normalize_chat_messages_for_dsv4,
    resolve_chat_thinking_options_from_json, sanitize_non_thinking_text,
};
use crate::types::{
    error_response, map_engine_error, next_req_id, resolve_min_tokens, unix_timestamp,
    validate_logprobs_limits, validate_requested_model, validate_sampling_and_unsupported_fields,
    CompletionRequest, RouterState, SERVER_VERSION,
};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use dsv4_model::{GenerateRequest, InferenceRuntime, PromptLogprobEntry, TokenDelta};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

pub(crate) async fn list_models(State(rstate): State<RouterState>) -> impl IntoResponse {
    let state = &rstate.inner;
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "dsv4",
            "max_model_len": state.max_model_len
        }]
    }))
}

pub(crate) async fn health_handler(State(rstate): State<RouterState>) -> impl IntoResponse {
    let ready = rstate
        .inner
        .runtime
        .as_ref()
        .is_some_and(|rt| rt.is_ready());
    if ready {
        (StatusCode::OK, Json(json!({ "status": "ok" })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "unavailable" })),
        )
    }
}

pub(crate) async fn version_handler() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "version": SERVER_VERSION })))
}

pub(crate) async fn metrics_handler(State(rstate): State<RouterState>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        rstate.inner.metrics.render_prometheus(),
    )
}

pub(crate) async fn tokenize_handler(
    State(rstate): State<RouterState>,
    Json(body): Json<Value>,
) -> Response {
    let state = &rstate.inner;
    let Some(runtime) = state.runtime.as_ref() else {
        return error_response(StatusCode::NOT_IMPLEMENTED, "dsv4-model runtime not attached");
    };
    let requested_model = match body.get("model") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => {
            return error_response(StatusCode::BAD_REQUEST, "`model` must be a string");
        }
    };
    if let Err(resp) = validate_requested_model(requested_model, &state.model_id) {
        return resp;
    }

    if let Some(messages) = body.get("messages").and_then(|v| v.as_array()) {
        let Some(tokenizer) = runtime.tokenizer() else {
            return error_response(StatusCode::NOT_IMPLEMENTED, "tokenizer not attached");
        };
        let add_gen = body
            .get("add_generation_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let thinking_opts = match resolve_chat_thinking_options_from_json(
            &body,
            runtime.engine_config().enable_thinking_default,
        ) {
            Ok(opts) => opts,
            Err(e) => return map_engine_error(e),
        };
        let top_tools = body.get("tools").and_then(|v| v.as_array()).map(Vec::as_slice);
        let norm_msgs = normalize_chat_messages_for_dsv4(messages, top_tools);
        match tokenizer.encode_chat_with_effort(
            &norm_msgs,
            thinking_opts.enable_thinking,
            thinking_opts.reasoning_effort,
            add_gen,
        ) {
            Ok(tokens) => Json(json!({
                "count": tokens.len(),
                "max_model_len": state.max_model_len,
                "tokens": tokens
            }))
            .into_response(),
            Err(e) => map_engine_error(e),
        }
    } else if let Some(prompt) = body.get("prompt").and_then(|v| v.as_str()) {
        let add_special = body
            .get("add_special_tokens")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        match runtime.encode_raw(prompt, add_special) {
            Ok(tokens) => Json(json!({
                "count": tokens.len(),
                "max_model_len": state.max_model_len,
                "tokens": tokens
            }))
            .into_response(),
            Err(e) => map_engine_error(e),
        }
    } else {
        error_response(StatusCode::BAD_REQUEST, "tokenize requires `messages` or `prompt`")
    }
}

fn parse_completion_prompt(
    prompt: &Value,
    runtime: &dyn InferenceRuntime,
    max_model_len: usize,
) -> Result<Vec<u32>, Response> {
    let prompt_tokens = match prompt {
        Value::Array(arr) => {
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                let Some(n) = v.as_u64().and_then(|x| u32::try_from(x).ok()) else {
                    return Err(error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid token id in prompt array",
                    ));
                };
                ids.push(n);
            }
            ids
        }
        Value::String(s) => runtime.encode_raw(s, true).map_err(map_engine_error)?,
        _ => {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "`prompt` must be string or token id array",
            ))
        }
    };
    if prompt_tokens.is_empty() || prompt_tokens.len() >= max_model_len {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "prompt length out of bounds",
        ));
    }
    Ok(prompt_tokens)
}

struct CompletionAccumulator {
    text: String,
    token_ids: Vec<u32>,
    token_logprobs: Vec<f32>,
    top_logprobs_list: Vec<Value>,
    prompt_logprobs_out: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
    finish_reason: Option<String>,
    cached_tokens: usize,
    completion_tokens: usize,
}

async fn collect_completion_deltas(
    mut rx: mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>,
    want_logprobs: bool,
    return_tokens_as_token_ids: bool,
) -> Result<CompletionAccumulator, Response> {
    let mut acc = CompletionAccumulator {
        text: String::new(),
        token_ids: Vec::new(),
        token_logprobs: Vec::new(),
        top_logprobs_list: Vec::new(),
        prompt_logprobs_out: None,
        finish_reason: None,
        cached_tokens: 0,
        completion_tokens: 0,
    };
    let mut last_comp = 0usize;

    while let Some(item) = rx.recv().await {
        let delta = item.map_err(map_engine_error)?;
        acc.cached_tokens = delta.cached_tokens;
        acc.completion_tokens = delta.completion_tokens;
        if delta.prompt_logprobs.is_some() && acc.prompt_logprobs_out.is_none() {
            acc.prompt_logprobs_out = delta.prompt_logprobs.clone();
        }
        acc.text.push_str(&sanitize_non_thinking_text(&delta.text));
        if delta.completion_tokens > last_comp {
            last_comp = delta.completion_tokens;
            acc.token_ids.push(delta.token_id);
            if want_logprobs {
                acc.token_logprobs.push(delta.logprob.unwrap_or(0.0));
                let mut top_map = Map::new();
                for entry in &delta.top_logprobs {
                    let key = if return_tokens_as_token_ids {
                        format!("token_id:{}", entry.token_id)
                    } else {
                        entry.token_text.clone()
                    };
                    top_map.insert(key, json!(entry.logprob));
                }
                acc.top_logprobs_list.push(Value::Object(top_map));
            }
        }
        if delta.finish_reason.is_some() {
            acc.finish_reason = delta.finish_reason;
        }
    }

    Ok(acc)
}

/// OpenAI `/v1/completions` handler supporting `kld_vllm.py` (`prompt: [u32]`, `prompt_logprobs`, `logprobs: K`).
pub(crate) async fn completions_handler(
    State(rstate): State<RouterState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let state = &rstate.inner;
    let Some(runtime) = state.runtime.as_ref().cloned() else {
        return error_response(StatusCode::NOT_IMPLEMENTED, "dsv4-model runtime not attached");
    };
    if let Err(resp) = validate_requested_model(req.model.as_deref(), &state.model_id) {
        return resp;
    }
    if req.stream {
        return error_response(
            StatusCode::BAD_REQUEST,
            "streaming is not supported on /v1/completions",
        );
    }
    if let Err(resp) = validate_sampling_and_unsupported_fields(
        req.top_p,
        req.stop.as_ref(),
        req.n,
        req.response_format.as_ref(),
        req.tool_choice.as_ref(),
        req.frequency_penalty,
        req.presence_penalty,
        req.logit_bias.as_ref(),
    ) {
        return resp;
    }
    let min_tokens_req = match resolve_min_tokens(req.min_tokens, req.min_new_tokens) {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    let prompt_tokens = match parse_completion_prompt(&req.prompt, runtime.as_ref(), state.max_model_len) {
        Ok(ids) => ids,
        Err(resp) => return resp,
    };

    let top_logprobs = match &req.logprobs {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0) as usize,
        Some(Value::Bool(true)) => 1,
        _ => 0,
    };
    if let Err(resp) = validate_logprobs_limits(
        rstate.max_logprobs,
        runtime.as_ref(),
        top_logprobs,
        req.prompt_logprobs,
        true,
    ) {
        return resp;
    }

    let want_logprobs = top_logprobs > 0;
    let max_tokens = req
        .max_tokens
        .unwrap_or(16)
        .min(state.max_model_len - prompt_tokens.len());
    if max_tokens == 0 {
        return error_response(StatusCode::BAD_REQUEST, "max_tokens must be >= 1");
    }
    let req_id = next_req_id("cmpl");
    let gen_req = GenerateRequest {
        request_id: req_id.clone(),
        prompt_tokens: prompt_tokens.clone(),
        min_tokens: min_tokens_req.min(max_tokens),
        max_tokens,
        temperature: req.temperature.unwrap_or(0.0).max(0.0),
        seed: Some(req.seed.unwrap_or_else(dsv4_model::next_random_seed)),
        ignore_eos: req.ignore_eos,
        enable_thinking: false,
        logprobs: want_logprobs,
        top_logprobs,
        prompt_logprobs: req.prompt_logprobs,
        return_tokens_as_token_ids: req.return_tokens_as_token_ids,
        return_token_ids: req.return_token_ids,
        cache_salt: req.cache_salt,
        prefix_junction_anchors: Vec::new(),
    };

    let rx = match runtime.submit(gen_req) {
        Ok(rx) => rx,
        Err(e) => return map_engine_error(e),
    };
    let acc = match collect_completion_deltas(rx, want_logprobs, req.return_tokens_as_token_ids).await {
        Ok(acc) => acc,
        Err(resp) => return resp,
    };

    let mut choice = json!({
        "index": 0,
        "text": acc.text,
        "finish_reason": acc.finish_reason.unwrap_or_else(|| "stop".to_owned())
    });
    if want_logprobs {
        choice["logprobs"] = json!({
            "token_logprobs": acc.token_logprobs,
            "top_logprobs": acc.top_logprobs_list
        });
    }
    if req.return_token_ids {
        choice["token_ids"] = json!(acc.token_ids);
        choice["prompt_token_ids"] = json!(prompt_tokens);
    }
    if let Some(ref plp) = acc.prompt_logprobs_out {
        choice["prompt_logprobs"] = format_prompt_logprobs_json(plp);
    }

    let mut resp = json!({
        "id": req_id,
        "object": "text_completion",
        "created": unix_timestamp(),
        "model": state.model_id.clone(),
        "choices": [choice],
        "usage": format_usage_json(prompt_tokens.len(), acc.completion_tokens, acc.cached_tokens)
    });
    if req.return_token_ids {
        resp["prompt_token_ids"] = json!(prompt_tokens);
    }
    if let Some(ref plp) = acc.prompt_logprobs_out {
        resp["prompt_logprobs"] = format_prompt_logprobs_json(plp);
    }

    (StatusCode::OK, Json(resp)).into_response()
}
