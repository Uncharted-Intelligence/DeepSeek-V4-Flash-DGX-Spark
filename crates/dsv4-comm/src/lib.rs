// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

mod backend;
pub mod bootstrap;
mod ffi;
pub mod hca;
pub mod roce;
mod single_rank;
mod types;

#[cfg(test)]
mod tests;

pub use backend::CommBackend;
pub use bootstrap::RendezvousControl;
pub use ffi::ROCE_HCTRL_SLOT_BYTES;
pub use hca::{
    allowed_cpus, discover_hcas, evict_other_threads_from_cpu, pick_proxy_cpu, probe_active_hcas,
    select_roce_v2_gid, HcaInfo,
};
pub use roce::{
    RoceConfig, RoceLayout, RoceOneshotComm, RoceStats, DEFAULT_MAX_BLOCKS, DEFAULT_MAX_BYTES,
    DEFAULT_MAX_GATHER_BYTES, DEFAULT_MAX_SLOT_BYTES, DEFAULT_SPIN_LIMIT, DEFAULT_THREADS,
    FUSED_MHC_HC, FUSED_MHC_HIDDEN, FUSED_MHC_MAX_ROWS, FUSED_MHC_PART_BYTES_PER_ROW,
    FUSED_MHC_PART_STRIDE, FUSED_PREFILL_MHC_CHUNK_ROWS, FUSED_PREFILL_MHC_MIN_SLOT_BYTES,
};
pub use single_rank::NoopComm;
pub use types::{
    AllReduceMhcArgs, AllReduceMhcPiggybackArgs, AllReduceMhcPostUpdateArgs,
    AllReduceMhcPrefillArgs, MarkovWalkArgs,
};
pub(crate) use types::{markov_head_mode, validate_markov_walk_args};
