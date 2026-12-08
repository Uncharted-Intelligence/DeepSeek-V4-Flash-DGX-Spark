// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

/// Prometheus metrics registry matching `bench/` Prometheus expectations.
#[derive(Debug, Default)]
pub struct MetricsRegistry {
    pub num_requests_running: AtomicI64,
    pub num_requests_waiting: AtomicI64,
    pub prefix_cache_queries_total: AtomicU64,
    pub prefix_cache_hits_total: AtomicU64,
    pub generation_tokens_total: AtomicU64,
    pub spec_decode_num_drafts_total: AtomicU64,
    pub spec_decode_num_draft_tokens_total: AtomicU64,
    pub spec_decode_num_accepted_tokens_total: AtomicU64,
    pub request_success_total: AtomicU64,
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(1024);
        let running = self.num_requests_running.load(Ordering::Relaxed);
        let waiting = self.num_requests_waiting.load(Ordering::Relaxed);
        let pc_queries = self.prefix_cache_queries_total.load(Ordering::Relaxed);
        let pc_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let gen_toks = self.generation_tokens_total.load(Ordering::Relaxed);
        let drafts = self.spec_decode_num_drafts_total.load(Ordering::Relaxed);
        let draft_toks = self.spec_decode_num_draft_tokens_total.load(Ordering::Relaxed);
        let accepted = self
            .spec_decode_num_accepted_tokens_total
            .load(Ordering::Relaxed);
        let success = self.request_success_total.load(Ordering::Relaxed);

        let _ = writeln!(out, "# TYPE vllm:num_requests_running gauge");
        let _ = writeln!(out, "vllm:num_requests_running {running}");
        let _ = writeln!(out, "# TYPE vllm:num_requests_waiting gauge");
        let _ = writeln!(out, "vllm:num_requests_waiting {waiting}");
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_queries_total counter");
        let _ = writeln!(out, "vllm:prefix_cache_queries_total {pc_queries}");
        let _ = writeln!(out, "# TYPE vllm:prefix_cache_hits_total counter");
        let _ = writeln!(out, "vllm:prefix_cache_hits_total {pc_hits}");
        let _ = writeln!(out, "# TYPE vllm:generation_tokens_total counter");
        let _ = writeln!(out, "vllm:generation_tokens_total {gen_toks}");
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_drafts_total counter");
        let _ = writeln!(out, "vllm:spec_decode_num_drafts_total {drafts}");
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_draft_tokens_total counter");
        let _ = writeln!(out, "vllm:spec_decode_num_draft_tokens_total {draft_toks}");
        let _ = writeln!(
            out,
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter"
        );
        let _ = writeln!(out, "vllm:spec_decode_num_accepted_tokens_total {accepted}");
        let _ = writeln!(out, "# TYPE vllm:request_success_total counter");
        let _ = writeln!(out, "vllm:request_success_total {success}");
        out
    }
}
