// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::kv_cache::MAX_SPEC_VERIFY_MARGIN;
use crate::scheduler::{DEFAULT_DECODE_YIELD_CHUNK_SIZE, DEFAULT_PREFILL_CHUNK_SIZE};
use dsv4_core::{EngineConfig, EngineError, Result};
use std::path::{Path, PathBuf};

pub(super) const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Legacy prefill indexer scratch sequence length reference (`36K`); live prefill now uses
/// `dsv4-attn` L2-tiled `<= 16 MiB` sub-batching (`reserve_indexer_scratch_subbatched`) with zero
/// chunk shattering up to `262,144` tokens.
pub const INDEXER_PREFILL_SCRATCH_MAX_SEQ: usize = 36_864;

/// Default `EdgeAgent` maximum verify rows (`sum_r (1 + k_r) <= 24`), keeping `B = 6..8` streams
/// packed inside the existing `24`-row CUDA graph without arena/indexer bloat.
pub const DEFAULT_MAX_VERIFY_ROWS: usize = 24;

/// Default adaptive DSpark draft block width (`7`, keeping `B=1` verify rows `1 + 7 = 8`
/// inside the `RX=8` MoE/dense tile without crossing the `RX=8->16` cliff).
/// `MAX_ADAPTIVE_DRAFT_TOKENS` (`7`) is the default window floor; `MAX_V4_ADAPTIVE_DRAFT_TOKENS`
/// (`10`) is the explicit max `--draft-tokens` width.
pub const DEFAULT_ADAPTIVE_DRAFT_TOKENS: usize = 7;
pub const MAX_ADAPTIVE_DRAFT_TOKENS: usize = 7;
pub const MAX_V4_ADAPTIVE_DRAFT_TOKENS: usize = 10;

/// Resolve boot-time `n_spec` for DSpark drafting with decoupled `--draft-tokens` (`1..=10`,
/// default `7..=8` clamped from checkpoint `dspark_block_size` when unset) and `--spec-tokens` / `--verify-cap`
/// (`ConfGateMode::Fixed(cap)`):
/// - When `enable_spec == false` or `num_nextn_predict_layers == 0`, returns `0`.
/// - When `draft_tokens` is `Some(k)` in `1..=MAX_V4_ADAPTIVE_DRAFT_TOKENS` (`1..=10`), returns `k`
///   (allowing explicit `--draft-tokens` overrides up to `10` and `--draft-tokens K --verify-cap c`).
/// - When `draft_tokens` is `None`, clamps `dspark_block_size` to `7..=8`
///   (`dspark_block_size.max(DEFAULT_ADAPTIVE_DRAFT_TOKENS).min(MAX_SPEC_VERIFY_MARGIN)`) so
///   adaptive `ConfGateMode::On` runs natively at `7..=8` by default, while preserving
///   backward-compatible fixed-cap expansion up to `MAX_SPEC_VERIFY_MARGIN` (`8`) for legacy
///   `--spec-tokens 8` sweeps.
pub fn resolve_boot_num_spec_tokens_with_draft(
    enable_spec: bool,
    num_nextn_predict_layers: usize,
    dspark_block_size: usize,
    draft_tokens: Option<usize>,
    confgate_fixed_cap: Option<usize>,
) -> usize {
    if !enable_spec || num_nextn_predict_layers == 0 {
        return 0;
    }
    if let Some(k) = draft_tokens {
        if (1..=MAX_V4_ADAPTIVE_DRAFT_TOKENS).contains(&k) {
            return k;
        }
    }
    let base_spec = dspark_block_size
        .max(DEFAULT_ADAPTIVE_DRAFT_TOKENS)
        .min(MAX_SPEC_VERIFY_MARGIN);
    match confgate_fixed_cap {
        Some(cap) if cap > base_spec && cap <= MAX_SPEC_VERIFY_MARGIN => cap,
        _ => base_spec,
    }
}

/// Backward-compatible wrapper around [`resolve_boot_num_spec_tokens_with_draft`] with `draft_tokens = None`.
pub fn resolve_boot_num_spec_tokens(
    enable_spec: bool,
    num_nextn_predict_layers: usize,
    dspark_block_size: usize,
    confgate_fixed_cap: Option<usize>,
) -> usize {
    resolve_boot_num_spec_tokens_with_draft(
        enable_spec,
        num_nextn_predict_layers,
        dspark_block_size,
        None,
        confgate_fixed_cap,
    )
}

/// Default SM count requested for the `GreenCtx` decode/verify co-scheduling side stream (`16` SMs
/// on GB10 cuts `mhc_compute_mixes` & `drafter_ctx` wave count 2x vs `8` SMs with zero regression).
pub const DEFAULT_GREEN_CTX_SMS: u32 = 16;

/// Environment variable overriding `GreenCtx::create_side_stream(device, min_sm_count)` (`16` default;
/// tunable for hardware with different SM counts, or `0` for regular non-blocking side stream).
pub const GREEN_CTX_SMS_ENV_VAR: &str = "DSV4_GREEN_CTX_SMS";

/// Parse an optional `DSV4_GREEN_CTX_SMS` string into requested Green Context SMs (`16` default).
pub fn parse_green_ctx_sms_str(raw: Option<&str>) -> u32 {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_GREEN_CTX_SMS,
        Some(val) => match val.parse::<u32>() {
            Ok(sms) => sms,
            Err(_) => {
                tracing::warn!(
                    env = GREEN_CTX_SMS_ENV_VAR,
                    value = val,
                    default_sms = DEFAULT_GREEN_CTX_SMS,
                    "invalid DSV4_GREEN_CTX_SMS value; falling back to default"
                );
                DEFAULT_GREEN_CTX_SMS
            }
        },
    }
}

/// Read `DSV4_GREEN_CTX_SMS` from the process environment (`16` default).
pub fn parse_green_ctx_sms_env() -> u32 {
    parse_green_ctx_sms_str(std::env::var(GREEN_CTX_SMS_ENV_VAR).ok().as_deref())
}

/// Boot options for launching a live real-weight GPU `Dsv4Engine`.
#[derive(Debug, Clone)]
pub struct LiveEngineOptions {
    pub engine_cfg: EngineConfig,
    /// Required when `engine_cfg.tp_size > 1` (`host:port`; RoCE uses `port + 1`).
    pub rendezvous: Option<String>,
    /// CUDA device ordinal (default `0`).
    pub device: i32,
    /// Chunked prefill token batch size for idle-GPU cold prefills (default `4096`).
    pub prefill_chunk_size: usize,
    /// Smaller prefill chunk size used while active decode streams are waiting (default `512`).
    pub decode_yield_chunk_size: usize,
    /// Minimum unified RAM headroom (GiB) kept free after all weights, scratch & KV pools (default `8.0`).
    pub kv_headroom_gib: f64,
    /// Enable CUDA Graph capture/replay for decode/verify & draft buckets (default `true`).
    pub enable_cuda_graphs: bool,
    /// Enable 3-layer DSpark MTP speculative drafter + confgate when present (default `true`).
    pub enable_spec: bool,
    /// Optional explicit DSpark draft block width (`1..=10`, default `None` => clamps checkpoint
    /// `dspark_block_size` to `7..=8`), decoupled from `confgate_fixed_cap` so adaptive
    /// `ConfGateMode::On` runs natively at `K=7..=8` by default or explicit `1..=10`.
    pub draft_tokens: Option<usize>,
    /// Optional fixed verify cap (`0..=n_spec`) pinning `ConfGateMode::Fixed(cap)` for per-cap cycle sweeps.
    pub confgate_fixed_cap: Option<usize>,
    /// Optional custom verify-cycle cost table `[C0..=Cn]` in ms overriding the shared `TP=1`/`TP=2`
    /// default (`DEFAULT_V4_FLASH_TP2_COST_MS`, prior GB10 `TP=2` fit; current-tree calibration pending verification).
    pub confgate_costs: Option<Vec<f32>>,
    /// Optional custom logistic calibration `(a_i, b_i)` overriding the shared `TP=1`/`TP=2` default
    /// (`DEFAULT_V4_FLASH_COEF`, prior GB10 `K=7` fit; current-tree calibration pending verification).
    pub confgate_coef: Option<Vec<(f32, f32)>>,
    /// Optional marginal per-draft-row cost multiplier for multi-request (`B >= 2`) joint confgate
    /// (`None` => `DEFAULT_DSV4_MULTI_ROW_SCALE = 0.9276`, prior GB10 `TP=2` fit shared for `TP=1`/`TP=2`).
    pub confgate_multi_scale: Option<f32>,
    /// Explicit RoCE HCA list (empty => auto-discover up to 2 active ConnectX-7 HCAs).
    pub roce_hcas: Vec<String>,
    /// Explicit RoCEv2 GID index (`None` => auto-select).
    pub roce_gid_index: Option<u32>,
    /// Move other process threads off the RDMA proxy CPU core during init (default `false`).
    pub isolate_proxy_cpu: bool,
    /// Hard `EdgeAgent` ceiling on total packed verify rows `sum_r (1 + k_r)` (default `24`,
    /// decoupled from `max_num_seqs` so `--max-num-seqs 8` stays inside `24`-row CUDA graphs).
    pub max_verify_rows: usize,
    /// Decode/verify 16-SM Green Context `side_stream` co-scheduling (`ffn_mhc || router+MoE+AR`,
    /// deferred `attn_mhc || full attention+AR`, `drafter_ctx || lm_head`; default `true`, disable
    /// with `--no-coschedule-side-stream`).
    pub coschedule_side_stream: bool,
    /// Requested SM partition count for `GreenCtx::create_side_stream` (`DSV4_GREEN_CTX_SMS`, default `16`).
    pub green_ctx_sms: u32,
    /// Optional explicit CPU DMA latency PM QoS target in microseconds (`--pm-qos-us`; `None`
    /// defers to `DSV4_PM_QOS_US` / `20 µs`, `< 0` disables).
    pub pm_qos_us: Option<i32>,
    /// Optional `wfmt` FP6 (`e2m3rel32`) overlay path (`--wfmt` / `DSV4_WFMT`) for V4 Flash dense linears.
    pub wfmt_path: Option<PathBuf>,
}

impl LiveEngineOptions {
    pub fn new(engine_cfg: EngineConfig) -> Self {
        Self {
            engine_cfg,
            rendezvous: None,
            device: 0,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            decode_yield_chunk_size: DEFAULT_DECODE_YIELD_CHUNK_SIZE,
            kv_headroom_gib: 8.0,
            enable_cuda_graphs: true,
            enable_spec: true,
            draft_tokens: None,
            confgate_fixed_cap: None,
            confgate_costs: None,
            confgate_coef: None,
            confgate_multi_scale: None,
            roce_hcas: Vec::new(),
            roce_gid_index: None,
            isolate_proxy_cpu: false,
            max_verify_rows: DEFAULT_MAX_VERIFY_ROWS,
            coschedule_side_stream: true,
            green_ctx_sms: DEFAULT_GREEN_CTX_SMS,
            pm_qos_us: None,
            wfmt_path: None,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.engine_cfg.validate()?;
        if self.max_verify_rows == 0 {
            return Err(EngineError::Config {
                field: "max_verify_rows".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        if self.prefill_chunk_size == 0 {
            return Err(EngineError::Config {
                field: "prefill_chunk_size".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        if self.decode_yield_chunk_size == 0 {
            return Err(EngineError::Config {
                field: "decode_yield_chunk_size".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        if !self.kv_headroom_gib.is_finite() || self.kv_headroom_gib < 0.0 {
            return Err(EngineError::Config {
                field: "kv_headroom_gib".to_owned(),
                reason: format!("must be finite and >= 0.0, got {}", self.kv_headroom_gib),
            });
        }
        if let Some(k) = self.draft_tokens {
            if k == 0 || k > MAX_V4_ADAPTIVE_DRAFT_TOKENS {
                return Err(EngineError::Config {
                    field: "draft_tokens".to_owned(),
                    reason: format!("must be in 1..={MAX_V4_ADAPTIVE_DRAFT_TOKENS}, got {k}"),
                });
            }
            if let Some(cap) = self.confgate_fixed_cap {
                if cap > k {
                    return Err(EngineError::Config {
                        field: "confgate_fixed_cap".to_owned(),
                        reason: format!("cap {cap} > draft_tokens {k}"),
                    });
                }
            }
        }
        if let Some(ref costs) = self.confgate_costs {
            if costs.is_empty() || !costs.iter().all(|c| c.is_finite() && *c > 0.0) {
                return Err(EngineError::Config {
                    field: "confgate_costs".to_owned(),
                    reason: "all cost entries must be finite and > 0".to_owned(),
                });
            }
        }
        if let Some(ref coef) = self.confgate_coef {
            if coef.is_empty() || !coef.iter().all(|(a, b)| a.is_finite() && b.is_finite()) {
                return Err(EngineError::Config {
                    field: "confgate_coef".to_owned(),
                    reason: "all coef entries must be finite".to_owned(),
                });
            }
        }
        if let Some(scale) = self.confgate_multi_scale {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(EngineError::Config {
                    field: "confgate_multi_scale".to_owned(),
                    reason: format!("must be finite and > 0, got {scale}"),
                });
            }
        }
        if self.engine_cfg.tp_size > 1 {
            let rv = self.rendezvous.as_deref().unwrap_or("").trim();
            if rv.is_empty() {
                return Err(EngineError::MissingField {
                    field: "rendezvous (required when tp_size > 1)".to_owned(),
                });
            }
            let _ = offset_rendezvous_port(rv, 1)?;
        }
        Ok(())
    }
}

/// Startup telemetry returned by `boot_live_engine` for server logs and readiness checks.
#[derive(Debug, Clone)]
pub struct LiveBootSummary {
    pub load_secs: f64,
    pub free_mem_gib: f64,
    pub total_mem_gib: f64,
    pub kv_num_blocks: usize,
    pub kv_token_capacity: usize,
    pub swa_ring_pages_per_seq: usize,
    pub arena_device_bytes: usize,
    pub prefill_chunk_size: usize,
    pub decode_yield_chunk_size: usize,
    pub enable_cuda_graphs: bool,
    pub enable_spec: bool,
    pub tp_size: usize,
    pub tp_rank: usize,
    pub green_ctx_active: bool,
    pub green_ctx_sms: usize,
}

/// Offsets the TCP port of a `host:port` (or `[ipv6]:port`) rendezvous endpoint by `delta`.
/// Used so `TcpRendezvousChannel` binds `port` and `RoceOneshotComm` binds `port + 1` with zero collision.
pub fn offset_rendezvous_port(addr: &str, delta: u16) -> Result<String> {
    let trimmed = addr.trim();
    let Some((host, port_str)) = trimmed.rsplit_once(':') else {
        return Err(EngineError::Config {
            field: "rendezvous".to_owned(),
            reason: format!("expected host:port, got {addr:?}"),
        });
    };
    if host.is_empty() {
        return Err(EngineError::Config {
            field: "rendezvous".to_owned(),
            reason: format!("empty host in {addr:?}"),
        });
    }
    let port: u16 = port_str.parse().map_err(|_| EngineError::Config {
        field: "rendezvous".to_owned(),
        reason: format!("invalid TCP port {port_str:?} in {addr:?}"),
    })?;
    let next_port = port.checked_add(delta).ok_or_else(|| EngineError::Config {
        field: "rendezvous".to_owned(),
        reason: format!("port {port} + {delta} overflows u16"),
    })?;
    Ok(format!("{host}:{next_port}"))
}

/// Issues `POSIX_FADV_DONTNEED` on every regular file inside `dir` so clean page cache
/// from model weights is immediately dropped from unified RAM before `cudaMemGetInfo()`
/// sees true free unified RAM. Silently ignores directories, vanished temp files, and I/O errors.
pub fn advise_dontneed_model_dir(dir: &Path) -> usize {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use std::os::unix::io::AsRawFd;
        const POSIX_FADV_DONTNEED: i32 = 4;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut advised = 0usize;
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() || meta.len() == 0 {
                continue;
            }
            if let Ok(file) = std::fs::File::open(entry.path()) {
                let rc = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
                if rc == 0 {
                    advised += 1;
                }
            }
        }
        advised
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = dir;
        0
    }
}

/// Parse `(MemTotal, MemAvailable)` in bytes from Linux `/proc/meminfo` contents.
pub fn parse_proc_meminfo_bytes(contents: &str) -> (Option<usize>, Option<usize>) {
    let mut mem_total = None;
    let mut mem_available = None;
    for line in contents.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<u64>() else {
            continue;
        };
        let unit_mult: u64 = match parts.next() {
            Some("kB") | Some("KB") => 1024,
            Some("mB") | Some("MB") => 1024 * 1024,
            Some("B") | None => 1,
            _ => 1024,
        };
        let bytes = val.saturating_mul(unit_mult) as usize;
        match key {
            "MemTotal:" => mem_total = Some(bytes),
            "MemAvailable:" => mem_available = Some(bytes),
            _ => {}
        }
        if mem_total.is_some() && mem_available.is_some() {
            break;
        }
    }
    (mem_total, mem_available)
}

/// Read `(MemTotal, MemAvailable)` in bytes from `/proc/meminfo` on Linux (`(None, None)` elsewhere).
pub fn linux_proc_meminfo_bytes() -> (Option<usize>, Option<usize>) {
    #[cfg(target_os = "linux")]
    {
        match std::fs::read_to_string("/proc/meminfo") {
            Ok(s) => parse_proc_meminfo_bytes(&s),
            Err(_) => (None, None),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        (None, None)
    }
}

/// Compute effective free unified/GPU memory in bytes for KV pool sizing.
///
/// On Linux unified-memory hosts (e.g. GB10, where `cuda_total` matches `/proc/meminfo`
/// `MemTotal` within 25%), `cudaMemGetInfo()` counts clean OS page cache (`buff/cache`) outside
/// `model_dir` as allocated, whereas `/proc/meminfo` `MemAvailable` accurately reports free +
/// immediately reclaimable clean cache without swapping (`pswpin == 0`). Returns
/// `cuda_free.max(mem_available).min(cuda_total)` on unified memory and falls back to `cuda_free`
/// on discrete GPUs or non-Linux hosts.
pub fn effective_free_kv_bytes(
    cuda_free: usize,
    cuda_total: usize,
    mem_total: Option<usize>,
    mem_available: Option<usize>,
) -> usize {
    let is_unified = match mem_total {
        Some(mt) if mt > 0 && cuda_total > 0 => {
            let lo = mt.saturating_mul(3) / 4;
            let hi = mt.saturating_mul(5) / 4;
            cuda_total >= lo && cuda_total <= hi
        }
        _ => false,
    };
    if is_unified {
        if let Some(avail) = mem_available {
            return cuda_free.max(avail).min(cuda_total);
        }
    }
    cuda_free
}
