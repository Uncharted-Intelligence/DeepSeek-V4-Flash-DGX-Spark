// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! CUDA Graph capture/replay runner for decode/verify & draft row buckets
//! (`[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]`), with clean eager fallback for larger prefill chunks.

use dsv4_core::{DevicePtr, EngineConfig, Result};
use dsv4_cuda::{CudaEvent, CudaGraphExec, CudaStream};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Distinguishes captured graph families so verify and draft graphs share no capture slots
/// and different scalar launch configurations never replay a stale graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GraphKind {
    DecodeVerify,
    DecodeVerifyShape {
        is_causal: bool,
        is_verify: bool,
        use_argmax: bool,
        overlap_draft: bool,
        seq_bucket: usize,
    },
    DraftStep,
    DraftStepShape {
        num_reqs: usize,
    },
    /// Ragged (`EdgeAgent`) and/or inline persistent GPU Markov (`CommBackend::markov_walk_greedy`)
    /// drafter CUDA graph keyed by `(num_reqs, max_n_spec, is_ragged, inline_markov)` so uniform
    /// (`req_n_spec_dev = NULL`) and ragged (`req_n_spec_dev != NULL`) graphs never alias.
    DraftStepRagged {
        num_reqs: usize,
        max_n_spec: usize,
        is_ragged: bool,
        inline_markov: bool,
    },
}

/// Low-level stream/event/graph driver interface implemented by real CUDA FFI or mock backends.
pub trait CudaGraphOps: Send + Sync {
    fn main_stream(&self) -> CudaStream;
    fn side_stream(&self) -> CudaStream;

    fn begin_capture(&self, stream: CudaStream) -> Result<()>;
    fn end_capture_instantiate(&self, stream: CudaStream) -> Result<CudaGraphExec>;
    fn launch_graph(&self, exec: CudaGraphExec, stream: CudaStream) -> Result<()>;
    fn destroy_graph(&self, exec: CudaGraphExec) -> Result<()>;

    fn create_event(&self) -> Result<CudaEvent>;
    fn record_event(&self, event: CudaEvent, stream: CudaStream) -> Result<()>;
    fn stream_wait_event(&self, stream: CudaStream, event: CudaEvent) -> Result<()>;
    fn synchronize_stream(&self, stream: CudaStream) -> Result<()>;

    /// Host-blocking wait for a recorded `CudaEvent` (no-op on mock ops).
    fn synchronize_event(&self, _event: CudaEvent) -> Result<()> {
        Ok(())
    }

    /// Stream-ordered async device-to-device copy (CUDA-graph capturable; no-op on mock ops).
    fn copy_d2d(
        &self,
        _stream: CudaStream,
        _dst: DevicePtr,
        _src: DevicePtr,
        _bytes: usize,
    ) -> Result<()> {
        Ok(())
    }

    /// Stream-ordered 2D pitched device-to-device copy (`width_bytes x height` rows from
    /// `src_pitch` to `dst_pitch`), CUDA-graph capturable. Defaults to per-row `copy_d2d`.
    #[allow(clippy::too_many_arguments)]
    fn copy_d2d_2d(
        &self,
        stream: CudaStream,
        dst: DevicePtr,
        dst_pitch: usize,
        src: DevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        for row in 0..height {
            self.copy_d2d(
                stream,
                dst.offset_bytes(row * dst_pitch),
                src.offset_bytes(row * src_pitch),
                width_bytes,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    GraphCaptured { bucket_rows: usize },
    GraphReplayed { bucket_rows: usize },
    Eager { rows: usize },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphRunnerStats {
    pub captures: u64,
    pub replays: u64,
    pub eager_runs: u64,
}

/// Manages captured CUDA graph executables keyed by `(GraphKind, bucket_rows)`.
pub struct CudaGraphRunner {
    ops: Arc<dyn CudaGraphOps>,
    buckets: Vec<usize>,
    graphs: BTreeMap<(GraphKind, usize), CudaGraphExec>,
    stats: GraphRunnerStats,
    enabled: bool,
}

impl CudaGraphRunner {
    pub fn new(ops: Arc<dyn CudaGraphOps>, engine_cfg: &EngineConfig, enabled: bool) -> Self {
        let mut buckets = engine_cfg.decode_graph_sizes.clone();
        buckets.sort_unstable();
        buckets.dedup();
        Self {
            ops,
            buckets,
            graphs: BTreeMap::new(),
            stats: GraphRunnerStats::default(),
            enabled,
        }
    }

    pub fn ops(&self) -> &Arc<dyn CudaGraphOps> {
        &self.ops
    }

    pub fn buckets(&self) -> &[usize] {
        &self.buckets
    }

    pub fn max_bucket(&self) -> usize {
        self.buckets.last().copied().unwrap_or(0)
    }

    pub fn stats(&self) -> GraphRunnerStats {
        self.stats
    }

    /// Smallest configured CUDA graph row bucket `>= rows`, or `None` for eager fallback.
    pub fn select_bucket(&self, rows: usize) -> Option<usize> {
        if !self.enabled || rows == 0 {
            return None;
        }
        self.buckets.iter().copied().find(|&b| b >= rows)
    }

    /// Execute `body(effective_rows)`:
    /// - Replays an already captured graph for `(kind, bucket)` when `allow_graph` and `rows <= max_bucket`.
    /// - Captures and immediately launches a new graph on first miss for that bucket.
    /// - Falls back to eager execution for prefill chunks or when `allow_graph == false`.
    pub fn run_step<F>(
        &mut self,
        kind: GraphKind,
        rows: usize,
        allow_graph: bool,
        body: F,
    ) -> Result<ExecutionMode>
    where
        F: FnOnce(usize, CudaStream) -> Result<()>,
    {
        let stream = self.ops.main_stream();
        let Some(bucket_rows) = allow_graph.then(|| self.select_bucket(rows)).flatten() else {
            body(rows, stream)?;
            self.stats.eager_runs += 1;
            return Ok(ExecutionMode::Eager { rows });
        };

        let key = (kind, bucket_rows);
        if let Some(&exec) = self.graphs.get(&key) {
            self.ops.launch_graph(exec, stream)?;
            self.stats.replays += 1;
            return Ok(ExecutionMode::GraphReplayed { bucket_rows });
        }

        self.ops.begin_capture(stream)?;
        let res = body(bucket_rows, stream);
        if let Err(err) = res {
            // Abort capture cleanly before propagating the error.
            let _ = self.ops.end_capture_instantiate(stream);
            return Err(err);
        }
        let exec = self.ops.end_capture_instantiate(stream)?;
        self.graphs.insert(key, exec);
        self.ops.launch_graph(exec, stream)?;
        self.stats.captures += 1;
        Ok(ExecutionMode::GraphCaptured { bucket_rows })
    }

    pub fn is_captured(&self, kind: GraphKind, bucket_rows: usize) -> bool {
        if self.graphs.contains_key(&(kind, bucket_rows)) {
            return true;
        }
        if kind == GraphKind::DecodeVerify {
            return self
                .graphs
                .keys()
                .any(|(k, r)| *r == bucket_rows && matches!(k, GraphKind::DecodeVerifyShape { .. }));
        }
        if kind == GraphKind::DraftStep {
            return self.graphs.keys().any(|(k, r)| {
                *r == bucket_rows && matches!(k, GraphKind::DraftStepRagged { num_reqs: 1, .. })
            });
        }
        false
    }

    pub fn clear(&mut self) -> Result<()> {
        let old = std::mem::take(&mut self.graphs);
        for (_, exec) in old {
            self.ops.destroy_graph(exec)?;
        }
        Ok(())
    }
}

impl Drop for CudaGraphRunner {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}
