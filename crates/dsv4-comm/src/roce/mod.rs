// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

mod collectives;
mod mhc;

use crate::bootstrap::RendezvousControl;
use crate::ffi::{self, Dsv4RoceCtx, PACK_BYTES, ROCE_ABI_VERSION};
use crate::hca::{discover_hcas, evict_other_threads_from_cpu, pick_proxy_cpu, select_roce_v2_gid};
use dsv4_core::{DType, DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Mutex;
use std::time::Duration;
use tracing::info;

pub const DEFAULT_MAX_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_MAX_GATHER_BYTES: usize = 16 * 1024 * 1024;
/// Upper cap on a single ring slot (`2 MiB`). Larger payloads (> 2 MiB, e.g. 20.97 MiB prefill AR
/// or `lm_head` / compressor AG) are automatically pipelined across the 4 ring slots in 2 MiB chunks,
/// overlapping GPU stage & reduce behind the 200GbE wire while keeping pinned UVA MR at ~24 MiB.
pub const DEFAULT_MAX_SLOT_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_THREADS: u32 = 512;
pub const DEFAULT_MAX_BLOCKS: u32 = 32;
pub const DEFAULT_SPIN_LIMIT: u32 = 20_000_000;
/// Geometry supported by `roce_oneshot_allreduce_mhc_post_collapse_norm_kernel` (`gridDim = rows <= 32 < 48 SMs`).
pub const FUSED_MHC_MAX_ROWS: usize = 32;
pub const FUSED_MHC_HIDDEN: usize = 5120;
pub const FUSED_MHC_HIDDEN_ALT: usize = 4096;
pub const FUSED_MHC_HC: usize = 4;
pub const FUSED_MHC_PART_STRIDE: usize = 28;
pub const FUSED_MHC_PART_BYTES_PER_ROW: usize = FUSED_MHC_PART_STRIDE * 4;
/// Rows per RoCE ring-slot chunk in `roce_pipelined_allreduce_mhc_prefill_kernel`
/// (`12` row-tiles x `16` rows = `192` rows for `H = 5120`, `15` x `16` = `240` for `H = 4096`;
/// both `<= 1,966,080 B <= 2 MiB`).
pub const FUSED_PREFILL_MHC_CHUNK_ROWS: usize = 192;
pub const FUSED_PREFILL_MHC_CHUNK_ROWS_4096: usize = 240;
pub const FUSED_PREFILL_MHC_MIN_SLOT_BYTES: usize =
    FUSED_PREFILL_MHC_CHUNK_ROWS * FUSED_MHC_HIDDEN * 2;
const PREFILL_MHC_TILES: usize = 15;
const PREFILL_MHC_KSPLITS: usize = 4;
const PREFILL_MHC_TILE_ROWS: usize = 16;
const PREFILL_MHC_PART_STRIDE: usize = 26;
/// Preallocated 4-slot K-split partial buffer sized for up to `15` tiles (`H = 4096`):
/// `4 * 15 * 4 * 16 * 26 * 4 B = 399,360 B`.
const PREFILL_MHC_KPART_BYTES: usize =
    ffi::ROCE_SLOTS * PREFILL_MHC_TILES * PREFILL_MHC_KSPLITS * PREFILL_MHC_TILE_ROWS
        * PREFILL_MHC_PART_STRIDE * 4;

#[inline]
pub const fn is_supported_fused_mhc_hidden(hidden: usize) -> bool {
    hidden == FUSED_MHC_HIDDEN || hidden == FUSED_MHC_HIDDEN_ALT
}

#[inline]
pub const fn fused_prefill_mhc_chunk_rows(hidden: usize) -> usize {
    if hidden == FUSED_MHC_HIDDEN_ALT {
        FUSED_PREFILL_MHC_CHUNK_ROWS_4096
    } else {
        FUSED_PREFILL_MHC_CHUNK_ROWS
    }
}
const SLOT_ALIGNMENT: usize = 4096;

#[derive(Debug, Clone)]
pub struct RoceConfig {
    pub tp_size: usize,
    pub tp_rank: usize,
    /// TCP bootstrap endpoint (`host:port`), provided via CLI/env (never hardcoded).
    pub rendezvous_addr: String,
    /// Explicit HCA list (empty => auto-discover up to 2 active RoCEv2 HCAs).
    pub hca_names: Vec<String>,
    /// Explicit RoCEv2 GID index (`None` => auto-select valid RoCEv2 GID).
    pub gid_index: Option<u32>,
    /// Maximum single all-reduce message bytes.
    pub max_bytes: usize,
    /// Maximum single-rank all-gather shard bytes.
    pub max_gather_bytes: usize,
    /// Dedicated CPU core for the RDMA proxy (`None` => auto-select highest-freq Cortex-X925).
    pub proxy_cpu_core: Option<usize>,
    /// Move other process threads off `proxy_cpu_core` during init.
    pub isolate_proxy_cpu: bool,
    pub spin_limit: u32,
    pub threads: u32,
    pub max_blocks: u32,
    pub bootstrap_timeout: Duration,
}

impl RoceConfig {
    pub fn new(tp_size: usize, tp_rank: usize, rendezvous_addr: impl Into<String>) -> Self {
        Self {
            tp_size,
            tp_rank,
            rendezvous_addr: rendezvous_addr.into(),
            hca_names: Vec::new(),
            gid_index: None,
            max_bytes: DEFAULT_MAX_BYTES,
            max_gather_bytes: DEFAULT_MAX_GATHER_BYTES,
            proxy_cpu_core: None,
            isolate_proxy_cpu: false,
            spin_limit: DEFAULT_SPIN_LIMIT,
            threads: DEFAULT_THREADS,
            max_blocks: DEFAULT_MAX_BLOCKS,
            bootstrap_timeout: Duration::from_secs(30),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(2..=16).contains(&self.tp_size) || self.tp_rank >= self.tp_size {
            return Err(EngineError::Topology {
                tp_size: self.tp_size,
                tp_rank: self.tp_rank,
                reason: "RoceOneshotComm supports 2..=16 ranks".to_owned(),
            });
        }
        if self.rendezvous_addr.trim().is_empty() {
            return Err(EngineError::MissingField {
                field: "rendezvous_addr".to_owned(),
            });
        }
        if self.max_bytes < PACK_BYTES {
            return Err(EngineError::Config {
                field: "max_bytes".to_owned(),
                reason: "must be >= 16 bytes".to_owned(),
            });
        }
        if self.threads < 32 || self.threads > 1024 || self.threads % 32 != 0 {
            return Err(EngineError::Config {
                field: "threads".to_owned(),
                reason: "must be a multiple of 32 in 32..=1024".to_owned(),
            });
        }
        if self.max_blocks == 0 || !self.max_blocks.is_power_of_two() {
            return Err(EngineError::Config {
                field: "max_blocks".to_owned(),
                reason: "must be a positive power of two".to_owned(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RoceLayout {
    pub recv_off: u64,
    pub flag_off: u64,
    pub send_off: u64,
    pub ctrl_off: u64,
    pub total_bytes: u64,
    pub flag_stride: u64,
    pub slots: u64,
}

impl RoceLayout {
    pub fn compute(world_size: usize, slot_bytes: usize) -> Result<Self> {
        let mut out = [0u64; 7];
        let rc = unsafe { ffi::dsv4_roce_layout(world_size as i32, slot_bytes as u64, out.as_mut_ptr()) };
        if rc != 0 {
            return Err(EngineError::Comm {
                op: "dsv4_roce_layout".to_owned(),
                reason: format!("invalid geometry world={world_size} slot_bytes={slot_bytes}"),
            });
        }
        Ok(Self {
            recv_off: out[0],
            flag_off: out[1],
            send_off: out[2],
            ctrl_off: out[3],
            total_bytes: out[4],
            flag_stride: out[5],
            slots: out[6],
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct RoceStats {
    pub ops_posted: u64,
    pub writes_completed: u64,
    pub last_seq: u64,
    pub per_hca_writes: Vec<u64>,
    pub per_hca_bytes: Vec<u64>,
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) / align * align
}

fn grid_blocks(size_packs: usize, threads: u32, max_blocks: u32) -> u32 {
    let packs_per_block = 2 * threads as usize;
    let required = ((size_packs + packs_per_block - 1) / packs_per_block).max(1) as u32;
    let pow2 = required.next_power_of_two();
    pow2.min(max_blocks)
}

struct StreamTracker {
    last_stream: Option<u64>,
    capture_id: u64,
    capture_stream: u64,
    order_event: u64,
    next_seq_hint: u32,
}

/// Dual-rail `libibverbs` + SM121 GPU one-shot RoCE communicator (`tp_size >= 2`).
pub struct RoceOneshotComm {
    tp_size: usize,
    tp_rank: usize,
    hca_names: Vec<String>,
    gid_index: u32,
    proxy_cpu: usize,
    slot_bytes: usize,
    threads: u32,
    max_blocks: u32,
    counter_classes: u32,
    spin_limit: u32,
    layout: RoceLayout,
    // Single pinned UVA host MR shared by GPU and ConnectX-7 HCAs.
    host_region: *mut u8,
    dev_region: u64,
    // Device-resident epoch, per-grid-class stage/tail counters, and poison word.
    counters_dev: u64,
    // Preallocated scratch for unaligned AR and split-V rank-local argmax partials.
    align_scratch_in: u64,
    align_scratch_out: u64,
    argmax_pairs_dev: u64,
    markov_scratch_dev: u64,
    prefill_mhc_kpart_dev: u64,
    argmax_partials_cap: usize,
    argmax_max_rows: usize,
    proxy: *mut Dsv4RoceCtx,
    control: Mutex<RendezvousControl>,
    stream_state: Mutex<StreamTracker>,
}

unsafe impl Send for RoceOneshotComm {}
unsafe impl Sync for RoceOneshotComm {}

struct InitGuard {
    host_raw: *mut c_void,
    counters_dev: u64,
    align_in: u64,
    align_out: u64,
    argmax_pairs: u64,
    markov_scratch: u64,
    prefill_mhc_kpart: u64,
    order_event: u64,
    proxy: *mut Dsv4RoceCtx,
}

impl Drop for InitGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.proxy.is_null() {
                ffi::dsv4_roce_destroy(self.proxy);
            }
            if self.order_event != 0 {
                let _ = ffi::dsv4_comm_event_destroy(self.order_event);
            }
            if self.prefill_mhc_kpart != 0 {
                let _ = ffi::dsv4_comm_device_free(self.prefill_mhc_kpart);
            }
            if self.markov_scratch != 0 {
                let _ = ffi::dsv4_comm_device_free(self.markov_scratch);
            }
            if self.argmax_pairs != 0 {
                let _ = ffi::dsv4_comm_device_free(self.argmax_pairs);
            }
            if self.align_out != 0 {
                let _ = ffi::dsv4_comm_device_free(self.align_out);
            }
            if self.align_in != 0 {
                let _ = ffi::dsv4_comm_device_free(self.align_in);
            }
            if self.counters_dev != 0 {
                let _ = ffi::dsv4_comm_device_free(self.counters_dev);
            }
            if !self.host_raw.is_null() {
                let _ = ffi::dsv4_comm_host_free(self.host_raw);
            }
        }
    }
}

impl InitGuard {
    fn alloc_device_buffers(
        &mut self,
        layout: &RoceLayout,
        slot_bytes: usize,
        counter_classes: u32,
        argmax_partials_cap: usize,
    ) -> Result<u64> {
        let mut dev_region = 0u64;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_host_alloc_uva(
                    layout.total_bytes as usize,
                    &mut self.host_raw,
                    &mut dev_region,
                )
            },
            "cudaHostAlloc(roce_region)",
        )?;

        let prefill_mhc_words = ffi::ROCE_SLOTS + 1 + ffi::ROCE_SLOTS * PREFILL_MHC_TILES;
        let counters_bytes = (2
            + (ffi::ROCE_SLOTS + 1) * counter_classes as usize
            + 2 * FUSED_MHC_MAX_ROWS
            + prefill_mhc_words)
            * 4;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_device_malloc_zero(counters_bytes, &mut self.counters_dev) },
            "cudaMalloc(roce_counters)",
        )?;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_device_malloc_zero(slot_bytes, &mut self.align_in) },
            "cudaMalloc(align_in)",
        )?;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_device_malloc_zero(slot_bytes, &mut self.align_out) },
            "cudaMalloc(align_out)",
        )?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_device_malloc_zero(
                    align_up(argmax_partials_cap * 8, PACK_BYTES),
                    &mut self.argmax_pairs,
                )
            },
            "cudaMalloc(argmax_pairs)",
        )?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_device_malloc_zero(ffi::MARKOV_SCRATCH_BYTES, &mut self.markov_scratch)
            },
            "cudaMalloc(markov_scratch)",
        )?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_device_malloc_zero(PREFILL_MHC_KPART_BYTES, &mut self.prefill_mhc_kpart)
            },
            "cudaMalloc(prefill_mhc_kpart)",
        )?;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_event_create(&mut self.order_event) },
            "cudaEventCreate(roce_order)",
        )?;
        Ok(dev_region)
    }
}

fn comm_err(op: &str, reason: impl Into<String>) -> EngineError {
    EngineError::Comm {
        op: op.to_owned(),
        reason: reason.into(),
    }
}

fn preload_comm_kernels() -> Result<()> {
    let mut integrated = 0i32;
    ffi::cuda_check(
        unsafe { ffi::dsv4_comm_is_integrated_gpu(&mut integrated) },
        "dsv4_comm_is_integrated_gpu",
    )?;
    if integrated == 0 {
        return Err(comm_err(
            "RoceOneshotComm::new",
            "one-shot RoCE requires an integrated unified-memory GPU (e.g. GB10)",
        ));
    }
    ffi::cuda_check(
        unsafe { ffi::dsv4_comm_preload_kernels() },
        "dsv4_comm_preload_kernels",
    )?;
    ffi::cuda_check(
        unsafe { ffi::dsv4_comm_markov_walk_preload() },
        "dsv4_comm_markov_walk_preload",
    )
}

impl RoceOneshotComm {
    pub fn new(cfg: &RoceConfig) -> Result<Self> {
        cfg.validate()?;
        let abi = unsafe { ffi::dsv4_roce_abi_version() };
        if abi != ROCE_ABI_VERSION {
            return Err(comm_err("roce_abi", format!("expected ABI {ROCE_ABI_VERSION}, got {abi}")));
        }
        preload_comm_kernels()?;

        let hca_names = discover_hcas(&cfg.hca_names)?;
        let gid_index = select_roce_v2_gid(&hca_names, cfg.gid_index)?;
        let proxy_cpu = pick_proxy_cpu(cfg.proxy_cpu_core)?;
        if cfg.isolate_proxy_cpu {
            let moved = evict_other_threads_from_cpu(proxy_cpu)?;
            info!(rank = cfg.tp_rank, proxy_cpu, moved, "isolated RDMA proxy CPU core");
        }

        let slot_bytes = align_up(
            cfg.max_bytes.max(cfg.max_gather_bytes).min(DEFAULT_MAX_SLOT_BYTES),
            SLOT_ALIGNMENT,
        );
        let layout = RoceLayout::compute(cfg.tp_size, slot_bytes)?;
        let counter_classes = cfg.max_blocks.trailing_zeros() + 1;
        let argmax_max_rows = 4096usize.min(slot_bytes / 8).max(1);
        let argmax_partials_cap = argmax_max_rows.max(64);

        let mut guard = InitGuard {
            host_raw: std::ptr::null_mut(),
            counters_dev: 0,
            align_in: 0,
            align_out: 0,
            argmax_pairs: 0,
            markov_scratch: 0,
            prefill_mhc_kpart: 0,
            order_event: 0,
            proxy: std::ptr::null_mut(),
        };
        let dev_region =
            guard.alloc_device_buffers(&layout, slot_bytes, counter_classes, argmax_partials_cap)?;

        let mut control = RendezvousControl::connect(
            &cfg.rendezvous_addr,
            cfg.tp_size,
            cfg.tp_rank,
            cfg.bootstrap_timeout,
        )?;
        Self::init_and_connect_proxy(
            &mut guard,
            &mut control,
            cfg,
            &hca_names,
            gid_index,
            proxy_cpu,
            slot_bytes,
            &layout,
        )?;

        let host_raw = guard.host_raw;
        let counters_dev = guard.counters_dev;
        let align_scratch_in = guard.align_in;
        let align_scratch_out = guard.align_out;
        let argmax_pairs_dev = guard.argmax_pairs;
        let markov_scratch_dev = guard.markov_scratch;
        let prefill_mhc_kpart_dev = guard.prefill_mhc_kpart;
        let order_event = guard.order_event;
        let proxy = guard.proxy;
        std::mem::forget(guard);

        if cfg.tp_rank == 0 {
            info!(
                tp_size = cfg.tp_size,
                hcas = ?hca_names,
                gid_index,
                proxy_cpu,
                slot_bytes,
                "RoceOneshotComm ready"
            );
        }

        Ok(Self {
            tp_size: cfg.tp_size,
            tp_rank: cfg.tp_rank,
            hca_names,
            gid_index,
            proxy_cpu,
            slot_bytes,
            threads: cfg.threads,
            max_blocks: cfg.max_blocks,
            counter_classes,
            spin_limit: cfg.spin_limit,
            layout,
            host_region: host_raw as *mut u8,
            dev_region,
            counters_dev,
            align_scratch_in,
            align_scratch_out,
            argmax_pairs_dev,
            markov_scratch_dev,
            prefill_mhc_kpart_dev,
            argmax_partials_cap,
            argmax_max_rows,
            proxy,
            control: Mutex::new(control),
            stream_state: Mutex::new(StreamTracker {
                last_stream: None,
                capture_id: 0,
                capture_stream: 0,
                order_event,
                next_seq_hint: 1,
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn init_and_connect_proxy(
        guard: &mut InitGuard,
        control: &mut RendezvousControl,
        cfg: &RoceConfig,
        hca_names: &[String],
        gid_index: u32,
        proxy_cpu: usize,
        slot_bytes: usize,
        layout: &RoceLayout,
    ) -> Result<()> {
        let c_names: Vec<CString> = hca_names
            .iter()
            .map(|n| {
                CString::new(n.as_str()).map_err(|_| EngineError::Config {
                    field: "hca_names".to_owned(),
                    reason: format!("NUL byte in HCA name {n:?}"),
                })
            })
            .collect::<Result<_>>()?;
        let c_ptrs: Vec<*const c_char> = c_names.iter().map(|s| s.as_ptr()).collect();

        let mut err_buf = [0i8; 512];
        guard.proxy = unsafe {
            ffi::dsv4_roce_create(
                cfg.tp_size as i32,
                cfg.tp_rank as i32,
                c_ptrs.as_ptr(),
                c_ptrs.len() as i32,
                gid_index as i32,
                proxy_cpu as i32,
                guard.host_raw,
                layout.total_bytes,
                slot_bytes as u64,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len() as u64,
            )
        };
        let proxy = guard.proxy;

        let blob_bytes = unsafe { ffi::dsv4_roce_blob_bytes() } as usize;
        let mut local_blob = vec![0u8; blob_bytes];
        let local_err = if proxy.is_null() {
            Some(
                unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                    .to_string_lossy()
                    .into_owned(),
            )
        } else {
            let rc = unsafe {
                ffi::dsv4_roce_local_blob(
                    proxy,
                    local_blob.as_mut_ptr() as *mut c_void,
                    local_blob.len() as u64,
                )
            };
            (rc != 0).then(|| "dsv4_roce_local_blob failed".to_owned())
        };

        let cfg_header = [
            ROCE_ABI_VERSION as u64,
            cfg.tp_size as u64,
            hca_names.len() as u64,
            slot_bytes as u64,
            layout.slots,
            layout.flag_stride,
            cfg.spin_limit as u64,
            cfg.threads as u64,
            cfg.max_blocks as u64,
        ];
        let mut exchange_msg = Vec::with_capacity(cfg_header.len() * 8 + blob_bytes);
        for v in cfg_header {
            exchange_msg.extend_from_slice(&v.to_le_bytes());
        }
        exchange_msg.extend_from_slice(&local_blob);

        control.collective_verdict("roce_create", local_err.as_deref())?;
        let all_msgs = control.all_gather_bytes(&exchange_msg)?;
        let hdr_len = cfg_header.len() * 8;
        let ref_hdr = &all_msgs[0][..hdr_len];
        let mut joined_blobs = Vec::with_capacity(blob_bytes * cfg.tp_size);
        for (r, msg) in all_msgs.iter().enumerate() {
            if msg.len() != hdr_len + blob_bytes {
                return Err(comm_err("roce_exchange", format!("rank {r} sent malformed exchange blob")));
            }
            if &msg[..hdr_len] != ref_hdr {
                return Err(comm_err("roce_exchange", format!("rank {r} protocol configuration differs from rank 0")));
            }
            joined_blobs.extend_from_slice(&msg[hdr_len..]);
        }

        let rc = unsafe {
            ffi::dsv4_roce_connect(
                proxy,
                joined_blobs.as_ptr() as *const c_void,
                joined_blobs.len() as u64,
            )
        };
        let connect_err = if rc != 0 {
            Some(Self::proxy_error_string(proxy))
        } else if unsafe { ffi::dsv4_roce_start(proxy) } != 0 {
            Some(Self::proxy_error_string(proxy))
        } else {
            None
        };
        control.collective_verdict("roce_connect_start", connect_err.as_deref())
    }

    fn proxy_error_string(proxy: *mut Dsv4RoceCtx) -> String {
        unsafe {
            let p = ffi::dsv4_roce_error(proxy);
            if p.is_null() {
                "unknown proxy error".to_owned()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    pub fn hca_names(&self) -> &[String] {
        &self.hca_names
    }

    pub fn gid_index(&self) -> u32 {
        self.gid_index
    }

    pub fn proxy_cpu(&self) -> usize {
        self.proxy_cpu
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    fn recv_base(&self) -> u64 {
        self.dev_region + self.layout.recv_off
    }

    fn flag_base(&self) -> u64 {
        self.dev_region + self.layout.flag_off
    }

    fn send_base(&self) -> u64 {
        self.dev_region + self.layout.send_off
    }

    fn ctrl_base(&self) -> u64 {
        self.dev_region + self.layout.ctrl_off
    }

    fn epoch_addr(&self) -> u64 {
        self.counters_dev
    }

    fn poison_addr(&self) -> u64 {
        self.counters_dev + 4 * (1 + (ffi::ROCE_SLOTS as u64 + 1) * self.counter_classes as u64)
    }

    fn counter_addrs(&self, blocks: u32) -> (u64, u64) {
        let class = blocks.trailing_zeros() as u64;
        let slots = ffi::ROCE_SLOTS as u64;
        let stage = self.counters_dev + 4 * (1 + class * slots);
        let tail = self.counters_dev + 4 * (1 + slots * self.counter_classes as u64 + class);
        (stage, tail)
    }

    /// Dedicated `(stage, tail)` counter addresses per `rows in 1..=FUSED_MHC_MAX_ROWS` so
    /// non-power-of-two `gridDim.x = rows` (`6`, `12`, `24`, ...) never share a modulo counter.
    fn fused_mhc_counter_addrs(&self, rows: u32) -> (u64, u64) {
        debug_assert!((1..=FUSED_MHC_MAX_ROWS as u32).contains(&rows));
        let idx = (rows - 1) as u64;
        let base_words = 2 + (ffi::ROCE_SLOTS as u64 + 1) * self.counter_classes as u64;
        let stage = self.counters_dev + 4 * (base_words + idx);
        let tail = self.counters_dev + 4 * (base_words + FUSED_MHC_MAX_ROWS as u64 + idx);
        (stage, tail)
    }

    /// Dedicated `(stage[4], tail, tile_ctr[4 * 12])` device counter addresses for the
    /// 48-CTA (`12` tiles x `4` K-splits) pipelined prefill RoCE+mHC kernel (never sharing
    /// modulo counters with power-of-two `counter_addrs`).
    fn prefill_mhc_counter_addrs(&self) -> (u64, u64, u64) {
        let base_words = 2
            + (ffi::ROCE_SLOTS as u64 + 1) * self.counter_classes as u64
            + 2 * FUSED_MHC_MAX_ROWS as u64;
        let stage = self.counters_dev + 4 * base_words;
        let tail = self.counters_dev + 4 * (base_words + ffi::ROCE_SLOTS as u64);
        let tile = self.counters_dev + 4 * (base_words + ffi::ROCE_SLOTS as u64 + 1);
        (stage, tail, tile)
    }

    fn ctrl_word(&self, index: usize) -> u32 {
        unsafe {
            let p = (self.host_region.add(self.layout.ctrl_off as usize) as *const u32).add(index);
            std::ptr::read_volatile(p)
        }
    }

    #[cfg(test)]
    pub(crate) fn ctrl_snapshot(&self) -> [u32; 7] {
        [
            self.ctrl_word(0),
            self.ctrl_word(1),
            self.ctrl_word(2),
            self.ctrl_word(3),
            self.ctrl_word(4),
            self.ctrl_word(5),
            self.ctrl_word(6),
        ]
    }

    #[cfg(test)]
    pub(crate) fn flag_word(&self, peer: usize, slot: usize, hca: usize) -> u32 {
        unsafe {
            let off = self.layout.flag_off as usize
                + (((peer * self.layout.slots as usize + slot) * self.hca_names.len() + hca)
                    * self.layout.flag_stride as usize);
            std::ptr::read_volatile(self.host_region.add(off) as *const u32)
        }
    }

    pub fn check_health(&self) -> Result<()> {
        if unsafe { ffi::dsv4_roce_failed(self.proxy) } != 0 {
            return Err(EngineError::Comm {
                op: "roce_proxy".to_owned(),
                reason: Self::proxy_error_string(self.proxy),
            });
        }
        let err_seq = self.ctrl_word(2);
        if err_seq != 0 {
            let peer = self.ctrl_word(3);
            let hca = self.ctrl_word(6);
            return Err(EngineError::Comm {
                op: "roce_timeout".to_owned(),
                reason: format!(
                    "rank {} timed out waiting for peer {peer} HCA {hca} at seq {err_seq}",
                    self.tp_rank
                ),
            });
        }
        Ok(())
    }

    pub fn stats(&self) -> RoceStats {
        let per_hca_writes = (0..self.hca_names.len())
            .map(|h| unsafe { ffi::dsv4_roce_hca_stat(self.proxy, h as i32, 0) })
            .collect();
        let per_hca_bytes = (0..self.hca_names.len())
            .map(|h| unsafe { ffi::dsv4_roce_hca_stat(self.proxy, h as i32, 1) })
            .collect();
        RoceStats {
            ops_posted: unsafe { ffi::dsv4_roce_stat(self.proxy, 0) },
            writes_completed: unsafe { ffi::dsv4_roce_stat(self.proxy, 1) },
            last_seq: unsafe { ffi::dsv4_roce_stat(self.proxy, 2) },
            per_hca_writes,
            per_hca_bytes,
        }
    }

    /// All-rank TCP control-plane barrier (useful between benchmark or initialization phases).
    pub fn control_barrier(&self) -> Result<()> {
        let mut ctrl = self.control.lock().map_err(|_| EngineError::Comm {
            op: "control_barrier".to_owned(),
            reason: "control lock poisoned".to_owned(),
        })?;
        ctrl.barrier()
    }

    /// Coordinated quiescent parking across all ranks (`quiescent-rdma-proxy-parking`):
    /// synchronizes the local CUDA stream, completes an all-rank TCP barrier, and
    /// parks the proxy thread on a Linux futex until `wake_from_park()`.
    pub fn enter_quiescent_park(&self, stream: CudaStream) -> Result<()> {
        let mut ctrl = self.control.lock().map_err(|_| EngineError::Comm {
            op: "enter_quiescent_park".to_owned(),
            reason: "control lock poisoned".to_owned(),
        })?;
        ctrl.quiescent_park_barrier(|| {
            ffi::cuda_check(
                unsafe { ffi::dsv4_comm_stream_sync(stream.0) },
                "cudaStreamSynchronize(quiescent_park)",
            )
        })?;
        unsafe { ffi::dsv4_roce_park_quiescent(self.proxy) };
        Ok(())
    }

    /// Wake the proxy thread from quiescent futex sleep before the next collective.
    pub fn wake_from_park(&self) {
        unsafe { ffi::dsv4_roce_wake_quiescent(self.proxy) };
    }

    pub fn is_parked(&self) -> bool {
        unsafe { ffi::dsv4_roce_is_parked(self.proxy) != 0 }
    }

    /// Send a host-control frame (`Some(bytes)`) or fallback sentinel (`None`) over the
    /// RDMA host-control side-channel (`dsv4_roce_hctrl_send`).
    pub fn host_ctrl_send(&self, seq: u32, payload: Option<&[u8]>) -> Result<()> {
        self.check_health()?;
        let (ptr, len) = match payload {
            Some(bytes) => {
                if bytes.len() > ffi::ROCE_HCTRL_SLOT_BYTES {
                    return Err(EngineError::Comm {
                        op: "roce_hctrl_send".to_owned(),
                        reason: format!(
                            "payload {} exceeds ROCE_HCTRL_SLOT_BYTES ({})",
                            bytes.len(),
                            ffi::ROCE_HCTRL_SLOT_BYTES
                        ),
                    });
                }
                (bytes.as_ptr() as *const c_void, bytes.len() as u32)
            }
            None => (std::ptr::null(), ffi::ROCE_HCTRL_FALLBACK_LEN),
        };
        let rc = unsafe { ffi::dsv4_roce_hctrl_send(self.proxy, ptr, len, seq) };
        if rc != 0 {
            return Err(EngineError::Comm {
                op: "roce_hctrl_send".to_owned(),
                reason: Self::proxy_error_string(self.proxy),
            });
        }
        Ok(())
    }

    /// Non-blocking poll for host-control frame `expected_seq`:
    /// - `Ok(None)`: not arrived yet
    /// - `Ok(Some(false))`: TCP fallback sentinel
    /// - `Ok(Some(true))`: payload copied into `out`
    pub fn host_ctrl_try_recv(&self, expected_seq: u32, out: &mut Vec<u8>) -> Result<Option<bool>> {
        if out.len() < ffi::ROCE_HCTRL_SLOT_BYTES {
            out.resize(ffi::ROCE_HCTRL_SLOT_BYTES, 0);
        }
        let mut out_len: u32 = 0;
        let rc = unsafe {
            ffi::dsv4_roce_hctrl_try_recv(
                self.proxy,
                expected_seq,
                out.as_mut_ptr() as *mut c_void,
                out.len() as u32,
                &mut out_len,
            )
        };
        if rc < 0 {
            return Err(EngineError::Comm {
                op: "roce_hctrl_try_recv".to_owned(),
                reason: Self::proxy_error_string(self.proxy),
            });
        }
        if rc == 0 {
            return Ok(None);
        }
        if out_len == ffi::ROCE_HCTRL_FALLBACK_LEN {
            return Ok(Some(false));
        }
        out.truncate(out_len as usize);
        Ok(Some(true))
    }

    /// Device pointer to the next send slot for GEMM epilogue mailbox writes
    /// (caller writes partial result directly into `send[slot]` and then invokes
    /// `all_reduce_from_mailbox` to eliminate the staging copy).
    /// Inside a CUDA graph, either keep a multiple-of-4 collective count per graph or use
    /// `mailbox_send_slots()` + `epoch_device_ptr()` to select `slot = (epoch + 1) & 3` on device.
    pub fn next_mailbox_send_ptr(&self) -> Result<DevicePtr> {
        let st = self.stream_state.lock().map_err(|_| EngineError::Comm {
            op: "next_mailbox_send_ptr".to_owned(),
            reason: "stream lock poisoned".to_owned(),
        })?;
        let slot = (st.next_seq_hint & (ffi::ROCE_SLOTS as u32 - 1)) as u64;
        Ok(DevicePtr(self.send_base() + slot * self.slot_bytes as u64))
    }

    /// First two ring-buffer send-slot device pointers (`[slot 0, slot 1]`, kept for backward
    /// compatibility; prefer `mailbox_send_slots()` for all 4 slots).
    pub fn mailbox_send_ptrs(&self) -> [DevicePtr; 2] {
        [
            DevicePtr(self.send_base()),
            DevicePtr(self.send_base() + self.slot_bytes as u64),
        ]
    }

    /// All 4 ring-buffer send-slot device pointers (`[slot 0..3]`) for dynamic
    /// epilogue mailbox addressing inside CUDA graphs (`slot = (epoch + 1) & 3`).
    pub fn mailbox_send_slots(&self) -> [DevicePtr; 4] {
        let sb = self.slot_bytes as u64;
        [
            DevicePtr(self.send_base()),
            DevicePtr(self.send_base() + sb),
            DevicePtr(self.send_base() + 2 * sb),
            DevicePtr(self.send_base() + 3 * sb),
        ]
    }

    /// Device pointer to the monotonically increasing `u32` collective epoch counter.
    pub fn epoch_device_ptr(&self) -> DevicePtr {
        DevicePtr(self.epoch_addr())
    }

    fn order_and_begin(&self, stream: CudaStream) -> Result<(std::sync::MutexGuard<'_, StreamTracker>, bool)> {
        self.wake_from_park();
        self.check_health()?;
        let mut st = self.stream_state.lock().map_err(|_| EngineError::Comm {
            op: "stream_order".to_owned(),
            reason: "stream lock poisoned".to_owned(),
        })?;
        let mut cap_id = 0u64;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_stream_capture_id(stream.0, &mut cap_id) },
            "cudaStreamGetCaptureInfo",
        )?;
        let capturing = cap_id != 0;
        if capturing {
            if cap_id != st.capture_id {
                st.capture_id = cap_id;
                st.capture_stream = stream.0;
            } else if stream.0 != st.capture_stream {
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_stream_wait_event(stream.0, st.order_event) },
                    "cudaStreamWaitEvent(roce_graph_order)",
                )?;
                st.capture_stream = stream.0;
            }
        } else if let Some(prev) = st.last_stream {
            if prev != stream.0 {
                ffi::cuda_check(
                    unsafe { ffi::dsv4_comm_stream_wait_event(stream.0, st.order_event) },
                    "cudaStreamWaitEvent(roce_order)",
                )?;
            }
        }
        Ok((st, capturing))
    }

    fn finish_order(
        st: &mut StreamTracker,
        stream: CudaStream,
        capturing: bool,
        ops_consumed: u32,
    ) -> Result<()> {
        st.next_seq_hint = st.next_seq_hint.wrapping_add(ops_consumed);
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_event_record(st.order_event, stream.0) },
            "cudaEventRecord(roce_order)",
        )?;
        if !capturing {
            st.last_stream = Some(stream.0);
        }
        Ok(())
    }
}

impl Drop for RoceOneshotComm {
    fn drop(&mut self) {
        unsafe {
            if !self.proxy.is_null() {
                ffi::dsv4_roce_destroy(self.proxy);
                self.proxy = std::ptr::null_mut();
            }
            if let Ok(st) = self.stream_state.lock() {
                let _ = ffi::dsv4_comm_event_destroy(st.order_event);
            }
            let _ = ffi::dsv4_comm_device_free(self.prefill_mhc_kpart_dev);
            let _ = ffi::dsv4_comm_device_free(self.markov_scratch_dev);
            let _ = ffi::dsv4_comm_device_free(self.argmax_pairs_dev);
            let _ = ffi::dsv4_comm_device_free(self.align_scratch_out);
            let _ = ffi::dsv4_comm_device_free(self.align_scratch_in);
            let _ = ffi::dsv4_comm_device_free(self.counters_dev);
            if !self.host_region.is_null() {
                let _ = ffi::dsv4_comm_host_free(self.host_region as *mut c_void);
                self.host_region = std::ptr::null_mut();
            }
        }
    }
}

impl crate::CommBackend for RoceOneshotComm {
    fn tp_size(&self) -> usize {
        self.tp_size
    }

    fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    fn all_reduce_inplace(
        &self,
        stream: CudaStream,
        buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
    ) -> Result<()> {
        self.all_reduce_impl(stream, buf, buf, num_elems, dtype, false)
    }

    fn all_gather_bytes(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
    ) -> Result<()> {
        RoceOneshotComm::all_gather_strided(self, stream, send_buf, recv_buf, send_bytes, send_bytes)
    }

    fn all_gather_strided(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
    ) -> Result<()> {
        RoceOneshotComm::all_gather_strided(self, stream, send_buf, recv_buf, send_bytes, row_bytes)
    }

    fn greedy_argmax(
        &self,
        stream: CudaStream,
        local_logits: DevicePtr,
        vocab_offset: usize,
        local_vocab: usize,
        rows: usize,
        out_token_ids: DevicePtr,
    ) -> Result<()> {
        self.greedy_argmax_typed(
            stream,
            local_logits,
            vocab_offset,
            local_vocab,
            rows,
            out_token_ids,
            DType::Bf16,
        )
    }

    fn broadcast_i32(
        &self,
        stream: CudaStream,
        buf: DevicePtr,
        count: usize,
        root_rank: usize,
    ) -> Result<()> {
        self.broadcast_i32_impl(stream, buf, count, root_rank)
    }

    fn greedy_argmax_dtype(
        &self,
        stream: CudaStream,
        local_logits: DevicePtr,
        vocab_offset: usize,
        local_vocab: usize,
        rows: usize,
        out_token_ids: DevicePtr,
        dtype: DType,
    ) -> Result<()> {
        self.greedy_argmax_typed(
            stream,
            local_logits,
            vocab_offset,
            local_vocab,
            rows,
            out_token_ids,
            dtype,
        )
    }

    fn supports_markov_walk_greedy(&self) -> bool {
        true
    }

    fn markov_walk_greedy(&self, stream: CudaStream, args: &crate::MarkovWalkArgs) -> Result<()> {
        self.markov_walk_greedy_impl(stream, args)
    }

    fn supports_fused_all_reduce_mhc(&self, rows: usize, hidden: usize, hc_mult: usize) -> bool {
        self.supports_fused_all_reduce_mhc_impl(rows, hidden, hc_mult)
    }

    fn all_reduce_mhc_post_collapse_norm(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcArgs,
    ) -> Result<()> {
        self.all_reduce_mhc_post_collapse_norm_impl(stream, args)
    }

    fn all_reduce_mhc_post_update(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPostUpdateArgs,
    ) -> Result<()> {
        self.all_reduce_mhc_post_update_impl(stream, args)
    }

    fn supports_fused_all_reduce_mhc_piggyback(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.supports_fused_all_reduce_mhc_piggyback_impl(rows, hidden, hc_mult)
    }

    fn all_reduce_mhc_piggyback_post_collapse_norm(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPiggybackArgs,
    ) -> Result<()> {
        self.all_reduce_mhc_piggyback_post_collapse_norm_impl(stream, args)
    }

    fn supports_fused_prefill_all_reduce_mhc(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.supports_fused_prefill_all_reduce_mhc_impl(rows, hidden, hc_mult)
    }

    fn all_reduce_mhc_post_collapse_norm_and_mixes_prefill(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPrefillArgs,
    ) -> Result<()> {
        self.all_reduce_mhc_post_collapse_norm_and_mixes_prefill_impl(stream, args)
    }
}
