// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::dsml::parse_dsv4_dsml_tool_calls;
use crate::sse::build_sse_response;
use crate::types::{
    error_response, map_engine_error, next_req_id, resolve_min_tokens, unix_timestamp,
    validate_logprobs_limits, validate_requested_model, validate_sampling_and_unsupported_fields,
    ChatCompletionRequest, RouterState,
};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use dsv4_loader::{ChatTokenizer, ReasoningEffort};
use dsv4_model::{GenerateRequest, InferenceRuntime, PromptLogprobEntry, TokenDelta};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

/// Resolve effective thinking mode matching `bench/` and `kld_vllm.py`.
pub fn resolve_enable_thinking(
    reasoning_effort: Option<&str>,
    top_level_enable: Option<bool>,
    kwargs_enable: Option<bool>,
    kwargs_thinking: Option<bool>,
    default_enable: bool,
) -> bool {
    if let Some(v) = kwargs_enable {
        return v;
    }
    if let Some(v) = kwargs_thinking {
        return v;
    }
    if let Some(v) = top_level_enable {
        return v;
    }
    if let Some(eff) = reasoning_effort {
        return !eff.eq_ignore_ascii_case("none")
            && !eff.eq_ignore_ascii_case("off")
            && eff != "0";
    }
    default_enable
}

pub(crate) fn resolve_enable_thinking_from_value(
    reasoning_effort: Option<&Value>,
    top_level_enable: Option<bool>,
    kwargs_enable: Option<bool>,
    kwargs_thinking: Option<bool>,
    default_enable: bool,
) -> bool {
    let effort_str = match reasoning_effort {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Number(n)) => {
            if n.as_f64().unwrap_or(0.0) <= 0.0 {
                Some("none")
            } else {
                Some("high")
            }
        }
        Some(Value::Bool(b)) => Some(if *b { "high" } else { "none" }),
        _ => None,
    };
    resolve_enable_thinking(
        effort_str,
        top_level_enable,
        kwargs_enable,
        kwargs_thinking,
        default_enable,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedChatThinkingOptions {
    pub(crate) enable_thinking: bool,
    pub(crate) reasoning_effort: Option<ReasoningEffort>,
}

fn non_null_value(v: Option<&Value>) -> Option<&Value> {
    v.filter(|val| !val.is_null())
}

fn non_null_bool(field: &str, v: Option<&Value>) -> dsv4_core::Result<Option<bool>> {
    match non_null_value(v) {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(dsv4_core::EngineError::Config {
            field: field.to_owned(),
            reason: format!("expected boolean, got {other}"),
        }),
    }
}

fn parse_reasoning_effort_value(
    val: Option<&Value>,
) -> dsv4_core::Result<Option<ReasoningEffort>> {
    match non_null_value(val) {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(ReasoningEffort::High)),
        Some(Value::Number(n)) if n.as_u64() == Some(0) => Ok(None),
        Some(Value::String(s))
            if s.eq_ignore_ascii_case("none")
                || s.eq_ignore_ascii_case("off")
                || s == "0" =>
        {
            Ok(None)
        }
        Some(v) => ReasoningEffort::parse_value(v),
    }
}

/// Resolves `enable_thinking` and `reasoning_effort` consistently across `/v1/chat/completions`
/// and `/tokenize`, treating JSON `null` identically to omitted fields.
pub(crate) fn resolve_chat_thinking_options(
    top_reasoning_effort: Option<&Value>,
    kwargs_reasoning_effort: Option<&Value>,
    top_level_enable: Option<bool>,
    kwargs_enable: Option<bool>,
    kwargs_thinking: Option<bool>,
    default_enable: bool,
) -> dsv4_core::Result<ResolvedChatThinkingOptions> {
    let effort_val =
        non_null_value(top_reasoning_effort).or_else(|| non_null_value(kwargs_reasoning_effort));
    let parsed_effort = parse_reasoning_effort_value(effort_val)?;
    let enable_thinking = resolve_enable_thinking_from_value(
        effort_val,
        top_level_enable,
        kwargs_enable,
        kwargs_thinking,
        default_enable,
    );
    let reasoning_effort = if enable_thinking { parsed_effort } else { None };
    Ok(ResolvedChatThinkingOptions {
        enable_thinking,
        reasoning_effort,
    })
}

pub(crate) fn resolve_chat_thinking_options_from_json(
    body: &Value,
    default_enable: bool,
) -> dsv4_core::Result<ResolvedChatThinkingOptions> {
    let kwargs = match non_null_value(body.get("chat_template_kwargs")) {
        None => None,
        Some(v) if v.is_object() => Some(v),
        Some(other) => {
            return Err(dsv4_core::EngineError::Config {
                field: "chat_template_kwargs".to_owned(),
                reason: format!("expected object, got {other}"),
            });
        }
    };
    resolve_chat_thinking_options(
        body.get("reasoning_effort"),
        kwargs.and_then(|k| k.get("reasoning_effort")),
        non_null_bool("enable_thinking", body.get("enable_thinking"))?,
        non_null_bool(
            "chat_template_kwargs.enable_thinking",
            kwargs.and_then(|k| k.get("enable_thinking")),
        )?,
        non_null_bool(
            "chat_template_kwargs.thinking",
            kwargs.and_then(|k| k.get("thinking")),
        )?,
        default_enable,
    )
}

/// Normalizes OpenAI Chat messages for `Dsv4ChatTokenizer`:
/// - Flattens structured text-part arrays (`[{"type":"text","text":"..."}]`) on `system`/`assistant`
///   messages into strings (leaving `user` arrays intact for `Dsv4ChatTokenizer` multimodal/tool_result).
/// - Attaches top-level OpenAI `tools` onto the system message when no message already carries `tools`.
pub(crate) fn normalize_chat_messages_for_dsv4(
    messages: &[Value],
    top_level_tools: Option<&[Value]>,
) -> Vec<Value> {
    let mut out: Vec<Value> = messages
        .iter()
        .map(|raw| {
            let Some(obj) = raw.as_object() else {
                return raw.clone();
            };
            let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
            if (role == "system" || role == "developer" || role == "assistant")
                && obj.get("content").is_some_and(Value::is_array)
            {
                if let Some(arr) = obj.get("content").and_then(Value::as_array) {
                    let text_parts: Vec<&str> = arr
                        .iter()
                        .filter_map(|part| {
                            if let Some(s) = part.as_str() {
                                Some(s)
                            } else if part.get("type").and_then(Value::as_str) == Some("text")
                                || part.get("text").is_some()
                            {
                                part.get("text").and_then(Value::as_str)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mut cloned = obj.clone();
                    cloned.insert("content".to_owned(), Value::String(text_parts.join("\n\n")));
                    return Value::Object(cloned);
                }
            }
            raw.clone()
        })
        .collect();

    if let Some(tools) = top_level_tools {
        if !tools.is_empty()
            && !out
                .iter()
                .any(|m| m.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty()))
        {
            if let Some(first_sys) = out
                .first_mut()
                .and_then(Value::as_object_mut)
                .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
            {
                first_sys.insert("tools".to_owned(), Value::Array(tools.to_vec()));
            } else {
                out.insert(
                    0,
                    json!({
                        "role": "system",
                        "content": "",
                        "tools": tools
                    }),
                );
            }
        }
    }
    out
}

pub(crate) fn sanitize_non_thinking_text(s: &str) -> String {
    if s.contains("<think>") || s.contains("</think>") {
        s.replace("<think>", "").replace("</think>", "")
    } else {
        s.to_owned()
    }
}

pub(crate) fn format_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

pub(crate) fn format_token_logprob_json(
    delta: &TokenDelta,
    return_tokens_as_token_ids: bool,
    runtime: &dyn InferenceRuntime,
) -> Value {
    let tok_str = if return_tokens_as_token_ids {
        format!("token_id:{}", delta.token_id)
    } else if !delta.text.is_empty() {
        delta.text.clone()
    } else {
        runtime
            .tokenizer()
            .and_then(|t| t.decode_tokens(&[delta.token_id]).ok())
            .unwrap_or_else(|| format!("token_id:{}", delta.token_id))
    };

    let top_list: Vec<Value> = delta
        .top_logprobs
        .iter()
        .map(|entry| {
            let entry_tok = if return_tokens_as_token_ids {
                format!("token_id:{}", entry.token_id)
            } else {
                entry.token_text.clone()
            };
            json!({
                "token": entry_tok,
                "logprob": entry.logprob
            })
        })
        .collect();

    json!({
        "token": tok_str,
        "logprob": delta.logprob.unwrap_or(0.0),
        "top_logprobs": top_list
    })
}

pub(crate) fn format_prompt_logprobs_json(
    prompt_lps: &[Option<Vec<PromptLogprobEntry>>],
) -> Value {
    let arr: Vec<Value> = prompt_lps
        .iter()
        .map(|pos| match pos {
            None => Value::Null,
            Some(entries) => {
                let mut m = Map::new();
                for e in entries {
                    m.insert(
                        e.token_id.to_string(),
                        json!({
                            "logprob": e.logprob,
                            "rank": e.rank
                        }),
                    );
                }
                Value::Object(m)
            }
        })
        .collect();
    Value::Array(arr)
}

fn compute_prefix_junction_anchors(
    tok: &dyn ChatTokenizer,
    norm_messages: &[Value],
    prompt_tokens: &[u32],
    enable_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
) -> Vec<usize> {
    let mut anchors = Vec::new();
    if norm_messages.len() < 2 || prompt_tokens.len() < 2 * dsv4_core::SWA_PAGE_TOKENS {
        return anchors;
    }
    let bs = dsv4_core::SWA_PAGE_TOKENS;
    let mut probe_prefix = |slice: &[Value]| {
        if let Ok(prefix_ids) =
            tok.encode_chat_with_effort(slice, enable_thinking, reasoning_effort, false)
        {
            let lcp = prompt_tokens
                .iter()
                .zip(prefix_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let j_blk = (lcp / bs) * bs;
            if j_blk >= 128 && j_blk < prompt_tokens.len() {
                anchors.push(j_blk);
            }
        }
    };
    if norm_messages[0]
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|r| r == "system")
    {
        probe_prefix(&norm_messages[..1]);
    }
    if norm_messages.len() >= 3 {
        probe_prefix(&norm_messages[..norm_messages.len() - 1]);
    }
    anchors.sort_unstable();
    anchors.dedup();
    anchors
}

pub(crate) async fn chat_completions(
    State(rstate): State<RouterState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let state = &rstate.inner;
    let Some(runtime) = state.runtime.as_ref().cloned() else {
        return error_response(
            StatusCode::NOT_IMPLEMENTED,
            "dsv4-model runtime not yet attached",
        );
    };
    if req.messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "`messages` must be non-empty");
    }
    if let Err(resp) = validate_requested_model(req.model.as_deref(), &state.model_id) {
        return resp;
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

    let top_logprobs = req.top_logprobs.unwrap_or(0);
    if let Err(resp) = validate_logprobs_limits(
        rstate.max_logprobs,
        runtime.as_ref(),
        top_logprobs,
        req.prompt_logprobs,
        false,
    ) {
        return resp;
    }
    let want_logprobs = req.logprobs || top_logprobs > 0;

    let thinking_opts = match resolve_chat_thinking_options(
        req.reasoning_effort.as_ref(),
        req.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.reasoning_effort.as_ref()),
        req.enable_thinking,
        req.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking),
        req.chat_template_kwargs.as_ref().and_then(|k| k.thinking),
        runtime.engine_config().enable_thinking_default,
    ) {
        Ok(opts) => opts,
        Err(e) => return map_engine_error(e),
    };
    let enable_thinking = thinking_opts.enable_thinking;
    let reasoning_effort = thinking_opts.reasoning_effort;

    let norm_messages = normalize_chat_messages_for_dsv4(&req.messages, req.tools.as_deref());
    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let has_tools = norm_messages
        .iter()
        .any(|m| m.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty()));
    let enable_tool_parsing = has_tools && !tool_choice_none;
    let Some(tok) = runtime.tokenizer() else {
        return error_response(StatusCode::NOT_IMPLEMENTED, "tokenizer not attached to runtime");
    };
    let prompt_tokens =
        match tok.encode_chat_with_effort(&norm_messages, enable_thinking, reasoning_effort, true)
        {
            Ok(ids) => ids,
            Err(e) => return map_engine_error(e),
        };

    if prompt_tokens.len() >= state.max_model_len {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt length {} exceeds max_model_len {}",
                prompt_tokens.len(),
                state.max_model_len
            ),
        );
    }

    let remaining_ctx = state.max_model_len - prompt_tokens.len();
    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(remaining_ctx)
        .min(remaining_ctx);
    if max_tokens == 0 {
        return error_response(StatusCode::BAD_REQUEST, "max_tokens must be >= 1");
    }

    let req_id = next_req_id("chatcmpl");
    let cache_salt = match (&req.cache_salt, req.cache_prompt) {
        (_, Some(false)) => Some(format!("nocache-{req_id}")),
        (Some(s), _) => Some(s.clone()),
        (None, _) => None,
    };
    let prefix_junction_anchors = compute_prefix_junction_anchors(
        tok,
        &norm_messages,
        &prompt_tokens,
        enable_thinking,
        reasoning_effort,
    );

    let gen_req = GenerateRequest {
        request_id: req_id.clone(),
        prompt_tokens: prompt_tokens.clone(),
        min_tokens: min_tokens_req.min(max_tokens),
        max_tokens,
        temperature: req.temperature.unwrap_or(1.0).max(0.0),
        seed: Some(req.seed.unwrap_or_else(dsv4_model::next_random_seed)),
        ignore_eos: req.ignore_eos,
        enable_thinking,
        logprobs: want_logprobs,
        top_logprobs,
        prompt_logprobs: req.prompt_logprobs,
        return_tokens_as_token_ids: req.return_tokens_as_token_ids,
        return_token_ids: req.return_token_ids,
        cache_salt,
        prefix_junction_anchors,
    };

    let rx = match runtime.submit(gen_req) {
        Ok(rx) => rx,
        Err(e) => return map_engine_error(e),
    };

    let model_name = state.model_id.clone();
    let created = unix_timestamp();

    if req.stream {
        let stream_opts = req.stream_options.unwrap_or_default();
        return build_sse_response(
            rx,
            runtime,
            req_id,
            model_name,
            created,
            prompt_tokens.len(),
            enable_thinking,
            enable_tool_parsing,
            want_logprobs,
            req.return_tokens_as_token_ids,
            req.return_token_ids,
            stream_opts.include_usage,
            stream_opts.continuous_usage_stats,
        );
    }

    collect_non_streaming_chat(
        rx,
        runtime.as_ref(),
        req_id,
        model_name,
        created,
        prompt_tokens,
        enable_thinking,
        enable_tool_parsing,
        want_logprobs,
        req.return_tokens_as_token_ids,
        req.return_token_ids,
    )
    .await
}

struct CollectedChat {
    content: String,
    reasoning: String,
    finish_reason: Option<String>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    token_ids: Vec<u32>,
    logprob_items: Vec<Value>,
    prompt_logprobs_out: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
}

#[allow(clippy::too_many_arguments)]
async fn collect_non_streaming_chat(
    mut rx: mpsc::UnboundedReceiver<dsv4_core::Result<TokenDelta>>,
    runtime: &dyn InferenceRuntime,
    req_id: String,
    model_name: String,
    created: u64,
    prompt_token_ids: Vec<u32>,
    enable_thinking: bool,
    enable_tool_parsing: bool,
    want_logprobs: bool,
    return_tokens_as_token_ids: bool,
    return_token_ids: bool,
) -> Response {
    let mut acc = CollectedChat {
        content: String::new(),
        reasoning: String::new(),
        finish_reason: None,
        prompt_tokens: prompt_token_ids.len(),
        cached_tokens: 0,
        completion_tokens: 0,
        token_ids: Vec::new(),
        logprob_items: Vec::new(),
        prompt_logprobs_out: None,
    };
    let mut last_comp = 0usize;

    while let Some(item) = rx.recv().await {
        let delta = match item {
            Ok(d) => d,
            Err(e) => return map_engine_error(e),
        };
        acc.prompt_tokens = delta.prompt_tokens;
        acc.cached_tokens = delta.cached_tokens;
        acc.completion_tokens = delta.completion_tokens;
        if delta.prompt_logprobs.is_some() && acc.prompt_logprobs_out.is_none() {
            acc.prompt_logprobs_out = delta.prompt_logprobs.clone();
        }
        if delta.is_thinking && enable_thinking {
            acc.reasoning.push_str(&delta.text);
        } else if !delta.is_thinking {
            if enable_thinking {
                acc.content.push_str(&delta.text);
            } else {
                acc.content.push_str(&sanitize_non_thinking_text(&delta.text));
            }
        }
        if delta.completion_tokens > last_comp {
            last_comp = delta.completion_tokens;
            acc.token_ids.push(delta.token_id);
            if want_logprobs {
                acc.logprob_items.push(format_token_logprob_json(
                    &delta,
                    return_tokens_as_token_ids,
                    runtime,
                ));
            }
        }
        if delta.finish_reason.is_some() {
            acc.finish_reason = delta.finish_reason;
        }
    }

    build_non_streaming_chat_response(
        acc,
        req_id,
        model_name,
        created,
        prompt_token_ids,
        enable_thinking,
        enable_tool_parsing,
        want_logprobs,
        return_token_ids,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_non_streaming_chat_response(
    mut acc: CollectedChat,
    req_id: String,
    model_name: String,
    created: u64,
    prompt_token_ids: Vec<u32>,
    enable_thinking: bool,
    enable_tool_parsing: bool,
    want_logprobs: bool,
    return_token_ids: bool,
) -> Response {
    let mut parsed_tool_calls: Vec<Value> = Vec::new();
    if enable_tool_parsing {
        if let Some((clean_content, calls)) = parse_dsv4_dsml_tool_calls(&acc.content, &req_id) {
            acc.content = clean_content;
            parsed_tool_calls = calls;
        }
    }

    let content_val = if !parsed_tool_calls.is_empty() && acc.content.trim().is_empty() {
        Value::Null
    } else {
        Value::String(acc.content)
    };
    let mut message = json!({ "role": "assistant", "content": content_val });
    if !parsed_tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(parsed_tool_calls);
    }
    // Strict thinking-off zero-leak invariant: omit `reasoning_content` completely when off.
    if enable_thinking && !acc.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(acc.reasoning);
    }

    let final_finish_reason = match acc.finish_reason {
        Some(ref r) if r == "stop" && message.get("tool_calls").is_some() => {
            "tool_calls".to_owned()
        }
        None if message.get("tool_calls").is_some() => "tool_calls".to_owned(),
        other => other.unwrap_or_else(|| "stop".to_owned()),
    };

    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": final_finish_reason
    });
    if want_logprobs {
        choice["logprobs"] = json!({ "content": acc.logprob_items });
    }
    if return_token_ids {
        choice["token_ids"] = json!(acc.token_ids);
    }

    let mut body = json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [choice],
        "usage": format_usage_json(acc.prompt_tokens, acc.completion_tokens, acc.cached_tokens)
    });
    if return_token_ids {
        body["prompt_token_ids"] = json!(prompt_token_ids);
    }
    if let Some(ref plp) = acc.prompt_logprobs_out {
        body["prompt_logprobs"] = format_prompt_logprobs_json(plp);
    }

    (StatusCode::OK, Json(body)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_chat_thinking_options_filters_json_null_and_validates_effort() {
        // Explicit `Value::Null` at top level falls back to `chat_template_kwargs.reasoning_effort`.
        let null_top = resolve_chat_thinking_options(
            Some(&Value::Null),
            Some(&json!("max")),
            None,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(null_top.enable_thinking);
        assert_eq!(null_top.reasoning_effort, Some(ReasoningEffort::Max));

        // JSON form with null `enable_thinking`, `thinking`, and `reasoning_effort`.
        let from_json = resolve_chat_thinking_options_from_json(
            &json!({
                "reasoning_effort": null,
                "enable_thinking": null,
                "chat_template_kwargs": {
                    "enable_thinking": null,
                    "thinking": null,
                    "reasoning_effort": "max"
                }
            }),
            false,
        )
        .unwrap();
        assert_eq!(from_json, null_top);

        // Top-level non-null beats nested kwargs.
        let top_wins = resolve_chat_thinking_options_from_json(
            &json!({
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "max"}
            }),
            false,
        )
        .unwrap();
        assert!(top_wins.enable_thinking);
        assert_eq!(top_wins.reasoning_effort, Some(ReasoningEffort::High));

        // Invalid non-null reasoning_effort errors even when enable_thinking is false.
        assert!(resolve_chat_thinking_options_from_json(
            &json!({"reasoning_effort": "bogus"}),
            false,
        )
        .is_err());
        assert!(resolve_chat_thinking_options_from_json(
            &json!({"enable_thinking": false, "reasoning_effort": "bogus"}),
            false,
        )
        .is_err());
        assert!(resolve_chat_thinking_options_from_json(
            &json!({"reasoning_effort": null, "chat_template_kwargs": {"reasoning_effort": 101}}),
            false,
        )
        .is_err());
        assert!(resolve_chat_thinking_options_from_json(
            &json!({"reasoning_effort": [1]}),
            false,
        )
        .is_err());
    }
}
