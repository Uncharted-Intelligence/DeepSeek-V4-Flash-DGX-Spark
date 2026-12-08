// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Opt-in CUDA-event phase profiler for eager prefill steps.

use super::LmHeadMode;
use dsv4_core::Result;
use dsv4_cuda::{CudaEvent, CudaStream};
use std::sync::OnceLock;

/// Returns `true` when `DSV4_PROFILE_TIMING=1` (or `true`/`yes`) is set in the environment.
/// Cached in a `OnceLock` so the hot path costs a single atomic load (zero overhead when unset).
pub fn profile_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DSV4_PROFILE_TIMING")
            .ok()
            .map(|v| {
                let s = v.trim();
                s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes")
            })
            .unwrap_or(false)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillPhase {
    EmbedMhc,
    AttnProj,
    AttnCore,
    RoceAttn,
    Mhc,
    Moe,
    RoceMoe,
    DrafterCtx,
    LmHead,
}

#[derive(Debug, Default)]
pub(super) struct EagerPhaseProfiler {
    events: Vec<CudaEvent>,
    spans: Vec<(PrefillPhase, usize, usize)>,
    used: usize,
    pending_meta: Option<(usize, usize, LmHeadMode)>,
}

impl EagerPhaseProfiler {
    fn reset(&mut self) {
        self.used = 0;
        self.spans.clear();
        self.pending_meta = None;
    }

    fn mark(&mut self, stream: CudaStream) -> Result<usize> {
        if self.used == self.events.len() {
            self.events.push(CudaEvent::create_with_timing()?);
        }
        let idx = self.used;
        self.events[idx].record(stream)?;
        self.used += 1;
        Ok(idx)
    }

    fn finish_span(
        &mut self,
        phase: PrefillPhase,
        start_idx: usize,
        stream: CudaStream,
    ) -> Result<usize> {
        let end_idx = self.mark(stream)?;
        self.spans.push((phase, start_idx, end_idx));
        Ok(end_idx)
    }

    pub(super) fn flush_log(&mut self, step_id: u64, tp_rank: usize, sync_if_needed: bool) {
        let Some((active_rows, final_rows, lm_head_mode)) = self.pending_meta.take() else {
            return;
        };
        if self.used == 0 || self.spans.is_empty() {
            return;
        }
        if sync_if_needed {
            let _ = self.events[self.used - 1].sync();
        }
        let mut embed_mhc_ms = 0.0f64;
        let mut attn_proj_ms = 0.0f64;
        let mut attn_core_ms = 0.0f64;
        let mut roce_attn_ms = 0.0f64;
        let mut mhc_ms = 0.0f64;
        let mut moe_ms = 0.0f64;
        let mut roce_moe_ms = 0.0f64;
        let mut drafter_ctx_ms = 0.0f64;
        let mut lm_head_ms = 0.0f64;

        for &(phase, s, e) in &self.spans {
            let ms = self.events[s]
                .elapsed_ms(self.events[e])
                .unwrap_or(0.0) as f64;
            match phase {
                PrefillPhase::EmbedMhc => embed_mhc_ms += ms,
                PrefillPhase::AttnProj => attn_proj_ms += ms,
                PrefillPhase::AttnCore => attn_core_ms += ms,
                PrefillPhase::RoceAttn => roce_attn_ms += ms,
                PrefillPhase::Mhc => mhc_ms += ms,
                PrefillPhase::Moe => moe_ms += ms,
                PrefillPhase::RoceMoe => roce_moe_ms += ms,
                PrefillPhase::DrafterCtx => drafter_ctx_ms += ms,
                PrefillPhase::LmHead => lm_head_ms += ms,
            }
        }
        let roce_ms = roce_attn_ms + roce_moe_ms;
        let layers_ms = embed_mhc_ms + attn_proj_ms + mhc_ms + moe_ms;
        let total_gpu_ms = self.events[0]
            .elapsed_ms(self.events[self.used - 1])
            .unwrap_or(0.0) as f64;

        tracing::info!(
            step_id,
            tp_rank,
            active_rows,
            final_rows,
            lm_head_mode = ?lm_head_mode,
            total_gpu_ms = format_args!("{:.3}", total_gpu_ms),
            layers_ms = format_args!("{:.3}", layers_ms),
            roce_ms = format_args!("{:.3}", roce_ms),
            attn_core_ms = format_args!("{:.3}", attn_core_ms),
            attn_proj_ms = format_args!("{:.3}", attn_proj_ms),
            moe_ms = format_args!("{:.3}", moe_ms),
            mhc_ms = format_args!("{:.3}", mhc_ms),
            roce_attn_ms = format_args!("{:.3}", roce_attn_ms),
            roce_moe_ms = format_args!("{:.3}", roce_moe_ms),
            embed_mhc_ms = format_args!("{:.3}", embed_mhc_ms),
            drafter_ctx_ms = format_args!("{:.3}", drafter_ctx_ms),
            lm_head_ms = format_args!("{:.3}", lm_head_ms),
            "DSV4_PROFILE_PREFILL"
        );
    }
}

impl Drop for EagerPhaseProfiler {
    fn drop(&mut self) {
        for ev in self.events.drain(..) {
            let _ = ev.destroy();
        }
    }
}

pub(super) struct StepProfiler<'a> {
    inner: &'a mut Option<EagerPhaseProfiler>,
    enabled: bool,
    cur: Option<usize>,
}

impl<'a> StepProfiler<'a> {
    pub(super) fn new(
        inner: &'a mut Option<EagerPhaseProfiler>,
        enabled: bool,
        stream: CudaStream,
    ) -> Result<Self> {
        let cur = if enabled {
            if let Some(ref mut p) = inner {
                p.reset();
                Some(p.mark(stream)?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            inner,
            enabled,
            cur,
        })
    }

    pub(super) fn mark(&mut self, phase: PrefillPhase, stream: CudaStream) -> Result<()> {
        if let (Some(ref mut p), Some(start_idx)) = (self.inner.as_mut(), self.cur) {
            self.cur = Some(p.finish_span(phase, start_idx, stream)?);
        }
        Ok(())
    }

    pub(super) fn finish(self, active_rows: usize, final_rows: usize, lm_head_mode: LmHeadMode) {
        let _ = self.cur;
        if self.enabled {
            if let Some(ref mut p) = self.inner {
                p.pending_meta = Some((active_rows, final_rows, lm_head_mode));
            }
        }
    }
}
