// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const IB_SYSFS: &str = "/sys/class/infiniband";
const CPU_SYSFS: &str = "/sys/devices/system/cpu";
const PROC_ROOT: &str = "/proc";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HcaInfo {
    pub name: String,
    pub active_gid_indices: Vec<u32>,
    pub roce_v2_gids: Vec<(u32, String)>,
    pub netdev_mtu: Option<u32>,
}

fn env_hca_list() -> Vec<String> {
    ["DSV4_ROCE_HCAS", "DSV4_ROCE_HCA", "NCCL_IB_HCA"]
        .into_iter()
        .filter_map(|var| env::var(var).ok())
        .map(|raw| {
            raw.split(',')
                .filter_map(|part| {
                    let s = part.trim().trim_start_matches(['=', '^']);
                    let dev = s.split(':').next().unwrap_or("").trim();
                    (!dev.is_empty()).then(|| dev.to_owned())
                })
                .collect::<Vec<_>>()
        })
        .find(|items| !items.is_empty())
        .unwrap_or_default()
}

pub fn default_gid_index_from_env() -> Option<u32> {
    ["DSV4_ROCE_GID_INDEX", "NCCL_IB_GID_INDEX"]
        .into_iter()
        .filter_map(|var| env::var(var).ok())
        .find_map(|raw| raw.trim().parse::<u32>().ok())
}

fn is_nonzero_gid(raw: &str) -> bool {
    let trimmed = raw.trim().replace(':', "");
    !trimmed.is_empty() && !trimmed.chars().all(|c| c == '0')
}

fn is_ipv4_mapped_gid(raw: &str) -> bool {
    raw.trim()
        .to_ascii_lowercase()
        .starts_with("0000:0000:0000:0000:0000:ffff:")
}

fn read_netdev_mtu(hca_dir: &Path) -> Option<u32> {
    fs::read_dir(hca_dir.join("device/net"))
        .ok()?
        .flatten()
        .find_map(|entry| {
            fs::read_to_string(entry.path().join("mtu"))
                .ok()?
                .trim()
                .parse::<u32>()
                .ok()
        })
}

fn read_port_gids(port_dir: &Path) -> (Vec<u32>, Vec<(u32, String)>) {
    let gids_dir = port_dir.join("gids");
    let types_dir = port_dir.join("gid_attrs/types");
    let Ok(entries) = fs::read_dir(&gids_dir) else {
        return (Vec::new(), Vec::new());
    };
    let mut indices: Vec<u32> = entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .collect();
    indices.sort_unstable();

    let mut active_indices = Vec::new();
    let mut roce_v2 = Vec::new();
    for idx in indices {
        let Ok(gid_val) = fs::read_to_string(gids_dir.join(idx.to_string())) else {
            continue;
        };
        if !is_nonzero_gid(&gid_val) {
            continue;
        }
        active_indices.push(idx);
        let gid_type = fs::read_to_string(types_dir.join(idx.to_string())).unwrap_or_default();
        if gid_type.contains("RoCE v2") {
            roce_v2.push((idx, gid_val.trim().to_owned()));
        }
    }
    (active_indices, roce_v2)
}

fn probe_single_hca(dev_dir: &Path) -> Option<HcaInfo> {
    let name = dev_dir.file_name()?.to_str()?.to_owned();
    let port1 = dev_dir.join("ports/1");
    let state = fs::read_to_string(port1.join("state")).ok()?;
    if !state.contains("ACTIVE") {
        return None;
    }
    let (active_gid_indices, roce_v2_gids) = read_port_gids(&port1);
    if active_gid_indices.is_empty() {
        return None;
    }
    Some(HcaInfo {
        name,
        active_gid_indices,
        roce_v2_gids,
        netdev_mtu: read_netdev_mtu(dev_dir),
    })
}

/// Inspect active IB/RoCE devices under `/sys/class/infiniband`.
pub fn probe_active_hcas() -> Vec<HcaInfo> {
    probe_active_hcas_in(Path::new(IB_SYSFS))
}

pub fn probe_active_hcas_in(root: &Path) -> Vec<HcaInfo> {
    let Ok(rd) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    dirs.sort();
    dirs.into_iter()
        .filter_map(|dev_dir| probe_single_hca(&dev_dir))
        .collect()
}

/// Discover up to 2 active RoCE HCAs (`configured` -> env -> sysfs active RoCEv2 devices).
pub fn discover_hcas(configured: &[String]) -> Result<Vec<String>> {
    let explicit = if !configured.is_empty() {
        configured.to_vec()
    } else {
        env_hca_list()
    };
    if !explicit.is_empty() {
        return Ok(explicit.into_iter().take(2).collect());
    }
    let active = probe_active_hcas();
    let v2_names: Vec<String> = active
        .iter()
        .filter(|h| !h.roce_v2_gids.is_empty())
        .map(|h| h.name.clone())
        .take(2)
        .collect();
    if !v2_names.is_empty() {
        return Ok(v2_names);
    }
    let fallback: Vec<String> = active.into_iter().map(|h| h.name).take(2).collect();
    if fallback.is_empty() {
        return Err(EngineError::Comm {
            op: "discover_hcas".to_owned(),
            reason: "no active RDMA/RoCE HCAs found under /sys/class/infiniband".to_owned(),
        });
    }
    Ok(fallback)
}

fn highest_shared_gid<'a>(
    infos: &[&HcaInfo],
    pred: impl Fn(&HcaInfo, u32) -> bool,
    candidates: impl Iterator<Item = u32>,
) -> Option<u32> {
    let mut shared: Vec<u32> = candidates
        .filter(|&idx| infos.iter().all(|h| pred(h, idx)))
        .collect();
    shared.sort_unstable();
    shared.last().copied()
}

/// Auto-select a RoCEv2 GID index valid across all selected HCAs.
/// Priority:
/// 1. `preferred` (or env override) if populated and RoCEv2 on every HCA;
/// 2. IPv4-mapped RoCEv2 GID shared across all HCAs (e.g. GID 5 on DGX Spark);
/// 3. Highest RoCEv2 GID shared across all HCAs (e.g. GID 3 on DGX Spark);
/// 4. Highest shared active GID, or `preferred.unwrap_or(3)` if sysfs metadata is absent.
pub fn select_roce_v2_gid(hca_names: &[String], preferred: Option<u32>) -> Result<u32> {
    let probed = probe_active_hcas();
    let infos: Vec<&HcaInfo> = hca_names
        .iter()
        .filter_map(|name| probed.iter().find(|h| &h.name == name))
        .collect();
    if infos.len() != hca_names.len() || infos.is_empty() {
        return Ok(preferred.or_else(default_gid_index_from_env).unwrap_or(3));
    }

    let has_roce_v2 = |h: &HcaInfo, idx: u32| h.roce_v2_gids.iter().any(|(i, _)| *i == idx);
    if let Some(pref) = preferred.or_else(default_gid_index_from_env) {
        if infos.iter().all(|h| has_roce_v2(h, pref)) {
            return Ok(pref);
        }
    }

    if let Some((idx, _)) = infos[0].roce_v2_gids.iter().find(|(idx, val)| {
        is_ipv4_mapped_gid(val)
            && infos
                .iter()
                .all(|h| h.roce_v2_gids.iter().any(|(i, v)| i == idx && is_ipv4_mapped_gid(v)))
    }) {
        return Ok(*idx);
    }

    if let Some(best) = highest_shared_gid(
        &infos,
        has_roce_v2,
        infos[0].roce_v2_gids.iter().map(|(i, _)| *i),
    ) {
        return Ok(best);
    }

    highest_shared_gid(
        &infos,
        |h, idx| h.active_gid_indices.contains(&idx),
        infos[0].active_gid_indices.iter().copied(),
    )
    .ok_or_else(|| EngineError::Comm {
        op: "select_roce_v2_gid".to_owned(),
        reason: format!("no shared active GID index across HCAs {hca_names:?}"),
    })
}

fn get_thread_affinity(tid: libc::pid_t) -> std::result::Result<libc::cpu_set_t, std::io::Error> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(set)
    }
}

/// Return the set of CPU IDs in the calling thread's current affinity mask.
pub fn allowed_cpus() -> Result<BTreeSet<usize>> {
    let set = get_thread_affinity(0).map_err(|e| EngineError::Comm {
        op: "sched_getaffinity".to_owned(),
        reason: e.to_string(),
    })?;
    let out = (0..(libc::CPU_SETSIZE as usize))
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
        .collect();
    Ok(out)
}

fn read_cpu_max_freq(cpu: usize, root: &Path) -> Option<u64> {
    let p = root.join(format!("cpu{cpu}/cpufreq/cpuinfo_max_freq"));
    fs::read_to_string(p).ok()?.trim().parse::<u64>().ok()
}

/// Pick the dedicated RDMA proxy core: uses `explicit` if given, else picks the
/// highest-numbered allowed CPU among those with maximum `cpuinfo_max_freq`
/// (selects a high-frequency Cortex-X925 core on DGX Spark GB10).
pub fn pick_proxy_cpu(explicit: Option<usize>) -> Result<usize> {
    let allowed = allowed_cpus()?;
    pick_proxy_cpu_from(explicit, &allowed, Path::new(CPU_SYSFS))
}

pub fn pick_proxy_cpu_from(
    explicit: Option<usize>,
    allowed: &BTreeSet<usize>,
    cpu_sysfs: &Path,
) -> Result<usize> {
    if allowed.is_empty() {
        return Err(EngineError::Comm {
            op: "pick_proxy_cpu".to_owned(),
            reason: "empty allowed CPU affinity set".to_owned(),
        });
    }
    if let Some(cpu) = explicit {
        if !allowed.contains(&cpu) {
            return Err(EngineError::Comm {
                op: "pick_proxy_cpu".to_owned(),
                reason: format!("requested proxy CPU {cpu} is not in allowed set {allowed:?}"),
            });
        }
        return Ok(cpu);
    }
    let best_cpu = allowed
        .iter()
        .copied()
        .max_by_key(|&cpu| (read_cpu_max_freq(cpu, cpu_sysfs).unwrap_or(0), cpu))
        .expect("allowed set non-empty");
    Ok(best_cpu)
}

/// Remove `proxy_cpu` from every other task in the current process so the
/// RDMA proxy thread has exclusive ownership of its Cortex-X925 core.
pub fn evict_other_threads_from_cpu(proxy_cpu: usize) -> Result<usize> {
    let allowed = allowed_cpus()?;
    if allowed.len() < 2 || !allowed.contains(&proxy_cpu) {
        return Ok(0);
    }
    let task_dir = Path::new(PROC_ROOT)
        .join(std::process::id().to_string())
        .join("task");
    let Ok(entries) = fs::read_dir(task_dir) else {
        return Ok(0);
    };

    let mut moved = 0usize;
    for entry in entries.flatten() {
        let Ok(tid) = entry.file_name().to_string_lossy().parse::<libc::pid_t>() else {
            continue;
        };
        let Ok(mut set) = get_thread_affinity(tid) else {
            continue;
        };
        unsafe {
            if !libc::CPU_ISSET(proxy_cpu, &set) || libc::CPU_COUNT(&set) <= 1 {
                continue;
            }
            libc::CPU_CLR(proxy_cpu, &mut set);
            if libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 {
                moved += 1;
            }
        }
    }
    Ok(moved)
}
