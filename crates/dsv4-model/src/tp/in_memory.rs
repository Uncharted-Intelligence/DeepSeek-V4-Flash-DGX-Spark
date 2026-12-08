// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! In-process multi-rank TP control channel for unit/integration tests without network I/O.

use super::wire::TpFrame;
use super::{DraftSeqInput, StepPlan, TpControlChannel};
use dsv4_core::{EngineError, Result};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

struct SharedQueue<T> {
    items: VecDeque<T>,
}

impl<T> Default for SharedQueue<T> {
    fn default() -> Self {
        Self {
            items: VecDeque::new(),
        }
    }
}

/// Deterministic in-process multi-rank TP control channel for multi-rank tests without network I/O.
pub struct InMemoryTpHub {
    tp_size: usize,
    queues: Vec<Arc<(Mutex<SharedQueue<TpFrame>>, Condvar)>>,
}

impl InMemoryTpHub {
    pub fn new(tp_size: usize) -> Result<Self> {
        if tp_size == 0 {
            return Err(EngineError::Topology {
                tp_size,
                tp_rank: 0,
                reason: "tp_size must be >= 1".to_owned(),
            });
        }
        let queues = (0..tp_size)
            .map(|_| Arc::new((Mutex::new(SharedQueue::default()), Condvar::new())))
            .collect();
        Ok(Self { tp_size, queues })
    }

    pub fn rank_channel(&self, tp_rank: usize) -> Result<InMemoryTpChannel> {
        if tp_rank >= self.tp_size {
            return Err(EngineError::Topology {
                tp_size: self.tp_size,
                tp_rank,
                reason: "tp_rank out of bounds".to_owned(),
            });
        }
        Ok(InMemoryTpChannel {
            tp_size: self.tp_size,
            tp_rank,
            queues: self.queues.clone(),
        })
    }
}

#[derive(Clone)]
pub struct InMemoryTpChannel {
    tp_size: usize,
    tp_rank: usize,
    queues: Vec<Arc<(Mutex<SharedQueue<TpFrame>>, Condvar)>>,
}

impl InMemoryTpChannel {
    fn push_frame(queue: &(Mutex<SharedQueue<TpFrame>>, Condvar), op: &str, frame: TpFrame) -> Result<()> {
        let (lock, cv) = queue;
        let mut q = lock.lock().map_err(|_| EngineError::Comm {
            op: op.to_owned(),
            reason: "mutex poisoned".to_owned(),
        })?;
        q.items.push_back(frame);
        cv.notify_one();
        Ok(())
    }

    fn pop_frame(queue: &(Mutex<SharedQueue<TpFrame>>, Condvar), op: &str) -> Result<TpFrame> {
        let (lock, cv) = queue;
        let mut q = lock.lock().map_err(|_| EngineError::Comm {
            op: op.to_owned(),
            reason: "mutex poisoned".to_owned(),
        })?;
        while q.items.is_empty() {
            q = cv.wait(q).map_err(|_| EngineError::Comm {
                op: op.to_owned(),
                reason: "condvar poisoned".to_owned(),
            })?;
        }
        q.items.pop_front().ok_or_else(|| EngineError::Comm {
            op: op.to_owned(),
            reason: "empty queue after wake".to_owned(),
        })
    }

    fn send_to_workers(&self, frame: TpFrame) -> Result<()> {
        for r in 1..self.tp_size {
            Self::push_frame(&self.queues[r], "inmem_tp_send", frame.clone())?;
        }
        Ok(())
    }

    fn send_to_rank0(&self, frame: TpFrame) -> Result<()> {
        Self::push_frame(&self.queues[0], "inmem_tp_send_rank0", frame)
    }

    fn recv_from_rank0(&self) -> Result<TpFrame> {
        Self::pop_frame(&self.queues[self.tp_rank], "inmem_tp_recv")
    }

    fn recv_from_worker(&self) -> Result<TpFrame> {
        Self::pop_frame(&self.queues[0], "inmem_tp_recv_worker")
    }
}

impl TpControlChannel for InMemoryTpChannel {
    fn tp_size(&self) -> usize {
        self.tp_size
    }

    fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    fn broadcast_step_plan(&self, plan: Option<&StepPlan>) -> Result<Option<StepPlan>> {
        if self.tp_size == 1 {
            return Ok(plan.cloned());
        }
        if self.tp_rank == 0 {
            self.send_to_workers(TpFrame::StepPlan(plan.cloned()))?;
            Ok(plan.cloned())
        } else {
            match self.recv_from_rank0()? {
                TpFrame::StepPlan(p) => Ok(p),
                other => Err(EngineError::Comm {
                    op: "broadcast_step_plan".to_owned(),
                    reason: format!("protocol desync: expected StepPlan frame, got {other:?}"),
                }),
            }
        }
    }

    fn broadcast_draft_reqs(&self, local_num_reqs: usize) -> Result<usize> {
        if self.tp_size == 1 {
            return Ok(local_num_reqs);
        }
        if self.tp_rank == 0 {
            self.send_to_workers(TpFrame::DraftReqs(local_num_reqs))?;
            Ok(local_num_reqs)
        } else {
            match self.recv_from_rank0()? {
                TpFrame::DraftReqs(n) => Ok(n),
                other => Err(EngineError::Comm {
                    op: "broadcast_draft_reqs".to_owned(),
                    reason: format!("protocol desync: expected DraftReqs frame, got {other:?}"),
                }),
            }
        }
    }

    fn broadcast_draft_plan(&self, local_plan: &[DraftSeqInput]) -> Result<Vec<DraftSeqInput>> {
        if self.tp_size == 1 {
            return Ok(local_plan.to_vec());
        }
        if self.tp_rank == 0 {
            let owned = local_plan.to_vec();
            self.send_to_workers(TpFrame::DraftPlan(owned.clone()))?;
            Ok(owned)
        } else {
            match self.recv_from_rank0()? {
                TpFrame::DraftPlan(p) => Ok(p),
                other => Err(EngineError::Comm {
                    op: "broadcast_draft_plan".to_owned(),
                    reason: format!("protocol desync: expected DraftPlan frame, got {other:?}"),
                }),
            }
        }
    }

    fn broadcast_caps(&self, local_caps: &[i32]) -> Result<(Vec<i32>, u64)> {
        if self.tp_size == 1 {
            return Ok((local_caps.to_vec(), 0));
        }
        if self.tp_rank == 0 {
            let owned = local_caps.to_vec();
            self.send_to_workers(TpFrame::Caps(owned.clone()))?;
            Ok((owned, 0))
        } else {
            match self.recv_from_rank0()? {
                TpFrame::Caps(agreed) => {
                    let mismatches = local_caps
                        .iter()
                        .zip(agreed.iter())
                        .filter(|(a, b)| a != b)
                        .count() as u64;
                    Ok((agreed, mismatches))
                }
                other => Err(EngineError::Comm {
                    op: "broadcast_caps".to_owned(),
                    reason: format!("protocol desync: expected Caps frame, got {other:?}"),
                }),
            }
        }
    }

    fn sync_min_usize(&self, local_val: usize) -> Result<usize> {
        if self.tp_size == 1 {
            return Ok(local_val);
        }
        if self.tp_rank == 0 {
            let mut min_val = local_val;
            for _ in 1..self.tp_size {
                match self.recv_from_worker()? {
                    TpFrame::SyncScalarUp(v) => min_val = min_val.min(v),
                    other => {
                        return Err(EngineError::Comm {
                            op: "inmem_sync_min_usize".to_owned(),
                            reason: format!(
                                "protocol desync: expected SyncScalarUp frame, got {other:?}"
                            ),
                        });
                    }
                }
            }
            self.send_to_workers(TpFrame::SyncScalarDown(min_val))?;
            Ok(min_val)
        } else {
            self.send_to_rank0(TpFrame::SyncScalarUp(local_val))?;
            match self.recv_from_rank0()? {
                TpFrame::SyncScalarDown(agreed) => Ok(agreed),
                other => Err(EngineError::Comm {
                    op: "inmem_sync_min_usize".to_owned(),
                    reason: format!(
                        "protocol desync: expected SyncScalarDown frame, got {other:?}"
                    ),
                }),
            }
        }
    }
}
