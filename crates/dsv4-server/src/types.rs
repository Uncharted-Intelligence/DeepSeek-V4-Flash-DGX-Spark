// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use dsv4_core::{EngineError, MetricsRegistry};
use dsv4_model::InferenceRuntime;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const SERVER_VERSION: &str = "dsv4-0.1.0";
pub(crate) const MAX_SUPPORTED_TOP_LOGPROBS: usize = 64;
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct ServerState {
    pub model_id: String,
    pub max_model_len: usize,
    pub metrics: Arc<MetricsRegistry>,
    pub runtime: Option<Arc<dyn InferenceRuntime>>,
}

#[derive(Clone)]
pub(crate) struct RouterState {
    pub(crate) inner: ServerState,
    pub(crate) max_logprobs: usize,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ChatTemplateKwargs {
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) thinking: Option<bool>,
    pub(crate) reasoning_effort: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamOptions {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) include_usage: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) continuous_usage_stats: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionRequest {
    pub(crate) model: Option<String>,
    pub(crate) messages: Vec<Value>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) min_tokens: Option<usize>,
    pub(crate) min_new_tokens: Option<usize>,
    pub(crate) max_completion_tokens: Option<usize>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) logit_bias: Option<Value>,
    pub(crate) stop: Option<Value>,
    pub(crate) n: Option<usize>,
    pub(crate) response_format: Option<Value>,
    pub(crate) seed: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) stream: bool,
    pub(crate) stream_options: Option<StreamOptions>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) ignore_eos: bool,
    pub(crate) cache_salt: Option<String>,
    pub(crate) cache_prompt: Option<bool>,
    pub(crate) reasoning_effort: Option<Value>,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) chat_template_kwargs: Option<ChatTemplateKwargs>,
    pub(crate) tools: Option<Vec<Value>>,
    pub(crate) tool_choice: Option<Value>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: Option<usize>,
    pub(crate) prompt_logprobs: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) return_tokens_as_token_ids: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) return_token_ids: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CompletionRequest {
    pub(crate) model: Option<String>,
    pub(crate) prompt: Value,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) min_tokens: Option<usize>,
    pub(crate) min_new_tokens: Option<usize>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) logit_bias: Option<Value>,
    pub(crate) stop: Option<Value>,
    pub(crate) n: Option<usize>,
    pub(crate) response_format: Option<Value>,
    pub(crate) seed: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) stream: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) ignore_eos: bool,
    pub(crate) cache_salt: Option<String>,
    pub(crate) tool_choice: Option<Value>,
    pub(crate) logprobs: Option<Value>,
    pub(crate) prompt_logprobs: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) return_tokens_as_token_ids: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) return_token_ids: bool,
}

pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

pub(crate) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn next_req_id(prefix: &str) -> String {
    let n = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{n}")
}

pub(crate) fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": "invalid_request_error",
                "code": status.as_u16()
            }
        })),
    )
        .into_response()
}

pub(crate) fn map_engine_error(err: EngineError) -> Response {
    let status = match err {
        EngineError::Config { .. }
        | EngineError::MissingField { .. }
        | EngineError::Capacity(_) => StatusCode::BAD_REQUEST,
        EngineError::Unimplemented(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error_response(status, err.to_string())
}

pub(crate) fn validate_logprobs_limits(
    router_max: usize,
    runtime: &dyn InferenceRuntime,
    top_logprobs: usize,
    prompt_logprobs: Option<usize>,
    short_messages: bool,
) -> Result<(), Response> {
    let max_lp = router_max
        .min(runtime.max_logprobs())
        .min(MAX_SUPPORTED_TOP_LOGPROBS);
    if top_logprobs > max_lp {
        let msg = if short_messages {
            "logprobs exceeds max_logprobs".to_owned()
        } else {
            format!("top_logprobs ({top_logprobs}) exceeds maximum supported ({max_lp})")
        };
        return Err(error_response(StatusCode::BAD_REQUEST, msg));
    }
    if let Some(plp) = prompt_logprobs {
        if plp > max_lp {
            let msg = if short_messages {
                "prompt_logprobs exceeds max_logprobs".to_owned()
            } else {
                format!("prompt_logprobs ({plp}) exceeds maximum supported ({max_lp})")
            };
            return Err(error_response(StatusCode::BAD_REQUEST, msg));
        }
    }
    Ok(())
}

pub(crate) fn validate_requested_model(
    requested: Option<&str>,
    served_model_id: &str,
) -> Result<(), Response> {
    match requested {
        None => Ok(()),
        Some(m) if m == served_model_id => Ok(()),
        Some(m) => Err(error_response(
            StatusCode::NOT_FOUND,
            format!("model {m:?} not found; served model is {served_model_id:?}"),
        )),
    }
}

pub(crate) fn resolve_min_tokens(
    min_tokens: Option<usize>,
    min_new_tokens: Option<usize>,
) -> Result<usize, Response> {
    match (min_tokens, min_new_tokens) {
        (Some(a), Some(b)) if a != b => Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("conflicting min_tokens ({a}) and min_new_tokens ({b})"),
        )),
        _ => Ok(min_tokens.or(min_new_tokens).unwrap_or(0)),
    }
}

fn validate_zero_penalty(field: &str, value: Option<f32>) -> Result<(), Response> {
    if let Some(v) = value {
        if !v.is_finite() || v != 0.0 {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                format!("{field} is not supported (only 0.0 or omitted is accepted)"),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sampling_and_unsupported_fields(
    top_p: Option<f32>,
    stop: Option<&Value>,
    n: Option<usize>,
    response_format: Option<&Value>,
    tool_choice: Option<&Value>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    logit_bias: Option<&Value>,
) -> Result<(), Response> {
    if let Some(tp) = top_p {
        if !tp.is_finite() || (tp - 1.0).abs() > 1e-6 {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "top_p sampling is not supported (only 1.0 or omitted is accepted)",
            ));
        }
    }
    validate_zero_penalty("frequency_penalty", frequency_penalty)?;
    validate_zero_penalty("presence_penalty", presence_penalty)?;
    if let Some(lb) = logit_bias {
        if !lb.is_null() {
            let empty_map = lb.as_object().is_some_and(serde_json::Map::is_empty);
            if !empty_map {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "logit_bias is not supported (only empty object {} or omitted is accepted)",
                ));
            }
        }
    }
    if let Some(v) = stop {
        if !v.is_null() {
            let empty_noop = match v {
                Value::String(s) => s.is_empty(),
                Value::Array(a) => a.is_empty(),
                _ => false,
            };
            if !empty_noop {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "stop sequences are not supported",
                ));
            }
        }
    }
    if let Some(num) = n {
        if num != 1 {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "only n=1 is supported",
            ));
        }
    }
    if let Some(rf) = response_format {
        if !rf.is_null() {
            let valid_text = rf.as_object().is_some_and(|obj| {
                obj.get("type").and_then(Value::as_str) == Some("text")
                    && obj.iter().all(|(k, v)| k == "type" || v.is_null())
            });
            if !valid_text {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "response_format is not supported",
                ));
            }
        }
    }
    if let Some(tc) = tool_choice {
        if !tc.is_null() {
            let valid = tc.as_str().is_some_and(|s| {
                s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("none")
            });
            if !valid {
                return Err(error_response(
                    StatusCode::BAD_REQUEST,
                    "unsupported tool_choice: only 'auto' and 'none' are supported",
                ));
            }
        }
    }
    Ok(())
}
