// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Tensor-parallel control-plane channel trait and single-rank pass-through.

use super::{DraftSeqInput, StepPlan};
use dsv4_core::Result;

/// Control-plane collective channel for step plans, drafter lockstep triggers, and rank-0 caps.
pub trait TpControlChannel: Send + Sync {
    fn tp_size(&self) -> usize;
    fn tp_rank(&self) -> usize;

    /// Rank 0 passes `Some(&plan)` to broadcast (`None` to stop workers); worker ranks pass `None`.
    fn broadcast_step_plan(&self, plan: Option<&StepPlan>) -> Result<Option<StepPlan>>;

    /// Rank 0 broadcasts how many active decode requests enter the drafter step (`0` = skip drafter).
    fn broadcast_draft_reqs(&self, local_num_reqs: usize) -> Result<usize> {
        Ok(local_num_reqs)
    }

    /// Rank 0 broadcasts exact per-request drafter metadata so all TP ranks stage identical inputs.
    fn broadcast_draft_plan(&self, local_plan: &[DraftSeqInput]) -> Result<Vec<DraftSeqInput>> {
        Ok(local_plan.to_vec())
    }

    /// Rank 0 broadcasts its verify caps; returns `(agreed_caps, local_mismatch_count)`.
    fn broadcast_caps(&self, local_caps: &[i32]) -> Result<(Vec<i32>, u64)>;

    /// Blocking control-plane all-reduce `min_r(local_val)` across all TP ranks (also acts as a
    /// full cross-rank barrier safe across arbitrarily asymmetric weight-load durations).
    fn sync_min_usize(&self, local_val: usize) -> Result<usize> {
        Ok(local_val)
    }

    /// Full cross-rank control-plane barrier (all ranks arrive before any rank proceeds).
    fn barrier(&self) -> Result<()> {
        let _ = self.sync_min_usize(1)?;
        Ok(())
    }
}

/// Zero-cost TP=1 pass-through coordinator.
#[derive(Debug, Default, Clone, Copy)]
pub struct LocalTpChannel;

impl TpControlChannel for LocalTpChannel {
    fn tp_size(&self) -> usize {
        1
    }

    fn tp_rank(&self) -> usize {
        0
    }

    fn broadcast_step_plan(&self, plan: Option<&StepPlan>) -> Result<Option<StepPlan>> {
        Ok(plan.cloned())
    }

    fn broadcast_draft_reqs(&self, local_num_reqs: usize) -> Result<usize> {
        Ok(local_num_reqs)
    }

    fn broadcast_draft_plan(&self, local_plan: &[DraftSeqInput]) -> Result<Vec<DraftSeqInput>> {
        Ok(local_plan.to_vec())
    }

    fn broadcast_caps(&self, local_caps: &[i32]) -> Result<(Vec<i32>, u64)> {
        Ok((local_caps.to_vec(), 0))
    }

    fn sync_min_usize(&self, local_val: usize) -> Result<usize> {
        Ok(local_val)
    }
}
