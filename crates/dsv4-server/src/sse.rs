// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::chat::{format_token_logprob_json, format_usage_json, sanitize_non_thinking_text};
use crate::dsml::{format_stream_tool_calls, ToolCallStreamFilter};
use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use dsv4_model::{InferenceRuntime, TokenDelta};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

struct SseState {
    rx: mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>,
    runtime: Arc<dyn InferenceRuntime>,
    req_id: String,
    model_name: String,
    created: u64,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    enable_thinking: bool,
    want_logprobs: bool,
    return_tokens_as_token_ids: bool,
    return_token_ids: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    sent_role: bool,
    sent_final_usage: bool,
    sent_done: bool,
    last_seen_comp: usize,
    pending_token_ids: Vec<u32>,
    tool_filter: ToolCallStreamFilter,
}

fn append_tail_to_delta(
    delta_obj: &mut Map<String, Value>,
    tool_filter: &mut ToolCallStreamFilter,
    calls_before: usize,
) {
    let (tail_text, tail_calls) = tool_filter.finish();
    if !tail_text.is_empty() {
        delta_obj.insert("content".to_owned(), Value::String(tail_text));
    }
    if !tail_calls.is_empty() {
        delta_obj.insert(
            "tool_calls".to_owned(),
            Value::Array(format_stream_tool_calls(tail_calls, calls_before)),
        );
    }
}

fn apply_delta_text_and_tools(st: &mut SseState, delta: &TokenDelta) -> Map<String, Value> {
    let mut delta_obj = Map::new();
    let calls_before = st.tool_filter.emitted_calls();

    if delta.is_thinking && st.enable_thinking {
        if !delta.text.is_empty() {
            delta_obj.insert(
                "reasoning_content".to_owned(),
                Value::String(delta.text.clone()),
            );
        }
        if delta.finish_reason.is_some() {
            append_tail_to_delta(&mut delta_obj, &mut st.tool_filter, calls_before);
        }
    } else if !delta.is_thinking {
        let clean = if st.enable_thinking {
            delta.text.clone()
        } else {
            sanitize_non_thinking_text(&delta.text)
        };
        let (mut out_text, mut out_calls) = st.tool_filter.push(&clean);
        if delta.finish_reason.is_some() {
            let (tail_text, tail_calls) = st.tool_filter.finish();
            out_text.push_str(&tail_text);
            out_calls.extend(tail_calls);
        }
        if !out_text.is_empty() {
            delta_obj.insert("content".to_owned(), Value::String(out_text));
        }
        if !out_calls.is_empty() {
            delta_obj.insert(
                "tool_calls".to_owned(),
                Value::Array(format_stream_tool_calls(out_calls, calls_before)),
            );
        }
    } else if delta.finish_reason.is_some() {
        append_tail_to_delta(&mut delta_obj, &mut st.tool_filter, calls_before);
    }

    delta_obj
}

fn process_sse_delta(st: &mut SseState, delta: TokenDelta) -> Option<String> {
    st.prompt_tokens = delta.prompt_tokens;
    st.cached_tokens = delta.cached_tokens;
    st.completion_tokens = delta.completion_tokens;

    let mut delta_obj = apply_delta_text_and_tools(st, &delta);

    let is_new_tok = delta.completion_tokens > st.last_seen_comp;
    if is_new_tok {
        st.last_seen_comp = delta.completion_tokens;
        if st.return_token_ids {
            st.pending_token_ids.push(delta.token_id);
        }
    }

    let logprobs_val = if st.want_logprobs && is_new_tok {
        json!({
            "content": [format_token_logprob_json(
                &delta,
                st.return_tokens_as_token_ids,
                st.runtime.as_ref()
            )]
        })
    } else {
        Value::Null
    };

    let eff_finish_reason = match delta.finish_reason {
        Some(ref r) if r == "stop" && st.tool_filter.emitted_calls() > 0 => {
            Some("tool_calls".to_owned())
        }
        other => other,
    };

    // Skip empty intermediate suppression frames unless they carry content, tool_calls, finish, or logprobs.
    if delta_obj.is_empty() && eff_finish_reason.is_none() && logprobs_val.is_null() {
        return None;
    }

    if !st.sent_role {
        delta_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
        st.sent_role = true;
    }

    let has_text_delta =
        delta_obj.contains_key("content") || delta_obj.contains_key("reasoning_content");
    let mut choice = json!({
        "index": 0,
        "delta": Value::Object(delta_obj),
        "finish_reason": eff_finish_reason
    });
    if st.return_token_ids && (has_text_delta || !st.pending_token_ids.is_empty()) {
        let chunk_toks: Vec<u32> = st.pending_token_ids.drain(..).collect();
        choice["token_ids"] = json!(chunk_toks);
    }
    if !logprobs_val.is_null() {
        choice["logprobs"] = logprobs_val;
    }

    let mut chunk = json!({
        "id": st.req_id,
        "object": "chat.completion.chunk",
        "created": st.created,
        "model": st.model_name,
        "choices": [choice]
    });
    if st.continuous_usage_stats {
        chunk["usage"] = format_usage_json(st.prompt_tokens, st.completion_tokens, st.cached_tokens);
    }

    Some(format!("data: {chunk}\n\n"))
}

fn finish_sse_stream(st: &mut SseState) -> String {
    let calls_before = st.tool_filter.emitted_calls();
    let (tail_text, tail_calls) = st.tool_filter.finish();
    if !tail_text.is_empty() || !tail_calls.is_empty() {
        let has_tail_text = !tail_text.is_empty();
        let mut delta_obj = Map::new();
        if !st.sent_role {
            delta_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
            st.sent_role = true;
        }
        if has_tail_text {
            delta_obj.insert("content".to_owned(), Value::String(tail_text));
        }
        if !tail_calls.is_empty() {
            delta_obj.insert(
                "tool_calls".to_owned(),
                Value::Array(format_stream_tool_calls(tail_calls, calls_before)),
            );
        }
        let mut choice = json!({
            "index": 0,
            "delta": Value::Object(delta_obj),
            "finish_reason": Value::Null
        });
        if st.return_token_ids && (has_tail_text || !st.pending_token_ids.is_empty()) {
            let chunk_toks: Vec<u32> = st.pending_token_ids.drain(..).collect();
            choice["token_ids"] = json!(chunk_toks);
        }
        let chunk = json!({
            "id": st.req_id,
            "object": "chat.completion.chunk",
            "created": st.created,
            "model": st.model_name,
            "choices": [choice]
        });
        return format!("data: {chunk}\n\n");
    }
    if st.include_usage && !st.sent_final_usage {
        st.sent_final_usage = true;
        let usage_chunk = json!({
            "id": st.req_id,
            "object": "chat.completion.chunk",
            "created": st.created,
            "model": st.model_name,
            "choices": [],
            "usage": format_usage_json(st.prompt_tokens, st.completion_tokens, st.cached_tokens)
        });
        return format!("data: {usage_chunk}\n\n");
    }
    st.sent_done = true;
    "data: [DONE]\n\n".to_owned()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_sse_response(
    rx: mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>,
    runtime: Arc<dyn InferenceRuntime>,
    req_id: String,
    model_name: String,
    created: u64,
    prompt_tokens: usize,
    enable_thinking: bool,
    enable_tool_parsing: bool,
    want_logprobs: bool,
    return_tokens_as_token_ids: bool,
    return_token_ids: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
) -> Response {
    let tool_filter = ToolCallStreamFilter::new(enable_tool_parsing, req_id.clone());
    let init = SseState {
        rx,
        runtime,
        req_id,
        model_name,
        created,
        prompt_tokens,
        cached_tokens: 0,
        completion_tokens: 0,
        enable_thinking,
        want_logprobs,
        return_tokens_as_token_ids,
        return_token_ids,
        include_usage,
        continuous_usage_stats,
        sent_role: false,
        sent_final_usage: false,
        sent_done: false,
        last_seen_comp: 0,
        pending_token_ids: Vec::new(),
        tool_filter,
    };

    let stream = futures_util::stream::unfold(init, |mut st| async move {
        if st.sent_done {
            return None;
        }
        loop {
            match st.rx.recv().await {
                Some(Ok(delta)) => {
                    if let Some(payload) = process_sse_delta(&mut st, delta) {
                        return Some((Ok::<_, Infallible>(payload), st));
                    }
                }
                Some(Err(err)) => {
                    st.sent_done = true;
                    let chunk = json!({
                        "error": { "message": err.to_string(), "type": "server_error" }
                    });
                    return Some((Ok::<_, Infallible>(format!("data: {chunk}\n\ndata: [DONE]\n\n")), st));
                }
                None => {
                    let payload = finish_sse_stream(&mut st);
                    return Some((Ok::<_, Infallible>(payload), st));
                }
            }
        }
    });

    let mut resp = Response::new(Body::from_stream(
        stream.map(|item| item.map(axum::body::Bytes::from)),
    ));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}
