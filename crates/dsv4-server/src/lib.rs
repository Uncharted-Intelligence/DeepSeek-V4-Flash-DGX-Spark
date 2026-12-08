// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

mod chat;
pub mod cli;
mod dsml;
mod handlers;
mod sse;
mod types;

use axum::routing::{get, post};
use axum::Router;
use types::{RouterState, MAX_SUPPORTED_TOP_LOGPROBS};

pub use chat::resolve_enable_thinking;
pub use cli::ServeCli;
pub use dsml::parse_dsv4_dsml_tool_calls;
pub use types::ServerState;

/// Builds the OpenAI-compatible + Prometheus HTTP router with default `max_logprobs = 64`:
/// `/v1/models`, `/health`, `/version`, `/metrics`, `/tokenize`, `/v1/chat/completions`, `/v1/completions`.
pub fn build_router(state: ServerState) -> Router {
    build_router_with_max_logprobs(state, MAX_SUPPORTED_TOP_LOGPROBS)
}

/// Builds the HTTP router enforcing an explicit `--max-logprobs` cap (clamped to `1..=64`).
pub fn build_router_with_max_logprobs(state: ServerState, max_logprobs: usize) -> Router {
    let router_state = RouterState {
        inner: state,
        max_logprobs: max_logprobs.clamp(1, MAX_SUPPORTED_TOP_LOGPROBS),
    };
    Router::new()
        .route("/v1/models", get(handlers::list_models))
        .route("/health", get(handlers::health_handler))
        .route("/version", get(handlers::version_handler))
        .route("/metrics", get(handlers::metrics_handler))
        .route("/tokenize", post(handlers::tokenize_handler))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(handlers::completions_handler))
        .with_state(router_state)
}
