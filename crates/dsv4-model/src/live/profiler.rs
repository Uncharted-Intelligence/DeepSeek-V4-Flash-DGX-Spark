// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::tp::StepKind;
use dsv4_core::Result;
use dsv4_cuda::CudaEvent;
use std::time::Instant;

/// Opt-in per-step CUDA-event + wall-clock profiler allocated ONLY when `DSV4_PROFILE_TIMING=1`.
pub(super) struct StepTimingProfiler {
    pub ev_fwd_start: CudaEvent,
    pub ev_fwd_end: CudaEvent,
    pub ev_draft_start: CudaEvent,
    pub ev_draft_fwd_end: CudaEvent,
    pub step_id: u64,
    pub kind: StepKind,
    pub active_rows: usize,
    pub bucket_rows: usize,
    pub verify_cap: Option<usize>,
    pub all_greedy: bool,
    pub graph_hit: bool,
    pub draft_graph_hit: bool,
    pub has_draft: bool,
    pub t_step_start: Instant,
    pub t_after_fwd: Instant,
    pub t_after_sample: Instant,
    pub t_after_draft_fwd: Instant,
    pub stage_ms: f64,
    pub fwd_ms: f64,
    pub sample_ms: f64,
    pub draft_stage_ms: f64,
    pub draft_fwd_ms: f64,
}

impl StepTimingProfiler {
    pub fn new() -> Result<Self> {
        let now = Instant::now();
        Ok(Self {
            ev_fwd_start: CudaEvent::create_with_timing()?,
            ev_fwd_end: CudaEvent::create_with_timing()?,
            ev_draft_start: CudaEvent::create_with_timing()?,
            ev_draft_fwd_end: CudaEvent::create_with_timing()?,
            step_id: 0,
            kind: StepKind::PrefillChunk,
            active_rows: 0,
            bucket_rows: 0,
            verify_cap: None,
            all_greedy: true,
            graph_hit: false,
            draft_graph_hit: false,
            has_draft: false,
            t_step_start: now,
            t_after_fwd: now,
            t_after_sample: now,
            t_after_draft_fwd: now,
            stage_ms: 0.0,
            fwd_ms: 0.0,
            sample_ms: 0.0,
            draft_stage_ms: 0.0,
            draft_fwd_ms: 0.0,
        })
    }
}

impl Drop for StepTimingProfiler {
    fn drop(&mut self) {
        let _ = self.ev_fwd_start.destroy();
        let _ = self.ev_fwd_end.destroy();
        let _ = self.ev_draft_start.destroy();
        let _ = self.ev_draft_fwd_end.destroy();
    }
}
