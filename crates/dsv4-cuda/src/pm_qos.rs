// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Linux CPU DMA latency PM QoS guard (`/dev/cpu_dma_latency`).
//!
//! Holding `/dev/cpu_dma_latency` open with a 4-byte little-endian `i32` microsecond target
//! below the GB10 `LPI-1/2/3` idle-state exit latency (`< 42 us`, default `20 us`) prevents
//! Grace CPU cores from entering deep C-states between CUDA graph launches and RoCE polls.
//!
//! Closing the file descriptor on [`Drop`] automatically releases the kernel PM QoS request.
//! On non-Linux hosts or when `/dev/cpu_dma_latency` is absent or lacks write permission,
//! [`PmQosGuard`] degrades cleanly to a no-op with [`PmQosStatus::Unavailable`].

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Kernel PM QoS character device path on Linux.
pub const PM_QOS_DEVICE_PATH: &str = "/dev/cpu_dma_latency";

/// Environment variable overriding the default PM QoS latency limit (in microseconds).
pub const PM_QOS_ENV_VAR: &str = "DSV4_PM_QOS_US";

/// Default CPU DMA latency target (`20 us < 42 us` GB10 `LPI-1/2/3` exit latency).
pub const DEFAULT_PM_QOS_US: i32 = 20;

/// Effective state of a [`PmQosGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PmQosStatus {
    /// Active: open file handle holds the PM QoS latency limit until dropped.
    Active { latency_us: i32, path: PathBuf },
    /// Explicitly disabled (`latency_us < 0` or `DSV4_PM_QOS_US=off|false|disable|disabled|none`).
    Disabled,
    /// Graceful no-op (non-Linux host, missing device, permission denied, or invalid env value).
    Unavailable { reason: String },
}

/// RAII guard holding `/dev/cpu_dma_latency` open for the lifetime of the engine.
#[derive(Debug)]
pub struct PmQosGuard {
    file: Option<File>,
    status: PmQosStatus,
}

impl PmQosGuard {
    /// Resolves target latency from `cli_us` > `DSV4_PM_QOS_US` > [`DEFAULT_PM_QOS_US`] (`20 us`)
    /// and acquires the Linux PM QoS handle (or returns a graceful no-op guard).
    ///
    /// Precedence:
    /// 1. `cli_us = Some(v)` (`v < 0` disables; `v >= 0` requests `v` us, including `0`).
    /// 2. `DSV4_PM_QOS_US` environment variable (integer us, `< 0`, or `off`/`false`/`disable`/`disabled`/`none`).
    /// 3. [`DEFAULT_PM_QOS_US`] (`20` us).
    pub fn from_env_or_cli(cli_us: Option<i32>) -> Self {
        let env_val = std::env::var(PM_QOS_ENV_VAR).ok();
        match resolve_latency_us(cli_us, env_val.as_deref()) {
            Ok(Some(us)) => Self::acquire(us),
            Ok(None) => Self::disabled(),
            Err(reason) => Self {
                file: None,
                status: PmQosStatus::Unavailable { reason },
            },
        }
    }

    /// Acquires `/dev/cpu_dma_latency` with `latency_us` (4-byte LE `i32`).
    /// Values `< 0` return [`PmQosStatus::Disabled`]; missing/unwritable device returns
    /// [`PmQosStatus::Unavailable`].
    pub fn acquire(latency_us: i32) -> Self {
        if latency_us < 0 {
            return Self::disabled();
        }
        #[cfg(target_os = "linux")]
        {
            Self::acquire_at_path(Path::new(PM_QOS_DEVICE_PATH), latency_us)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = latency_us;
            Self {
                file: None,
                status: PmQosStatus::Unavailable {
                    reason: format!("{PM_QOS_DEVICE_PATH} is only supported on Linux"),
                },
            }
        }
    }

    /// Opens `path` write-only (without `O_CREAT`/`O_TRUNC`), writes `latency_us` as 4-byte
    /// little-endian `i32`, and retains the open file handle until dropped.
    pub fn acquire_at_path(path: &Path, latency_us: i32) -> Self {
        if latency_us < 0 {
            return Self::disabled();
        }
        let mut file = match OpenOptions::new().write(true).open(path) {
            Ok(f) => f,
            Err(err) => {
                return Self {
                    file: None,
                    status: PmQosStatus::Unavailable {
                        reason: format!("failed to open {}: {err}", path.display()),
                    },
                };
            }
        };
        let bytes = latency_us.to_le_bytes();
        if let Err(err) = file.write_all(&bytes).and_then(|()| file.flush()) {
            return Self {
                file: None,
                status: PmQosStatus::Unavailable {
                    reason: format!("failed to write {} us to {}: {err}", latency_us, path.display()),
                },
            };
        }
        Self {
            file: Some(file),
            status: PmQosStatus::Active {
                latency_us,
                path: path.to_path_buf(),
            },
        }
    }

    /// Returns an inert disabled guard (holds no file descriptor).
    pub fn disabled() -> Self {
        Self {
            file: None,
            status: PmQosStatus::Disabled,
        }
    }

    /// Current PM QoS guard status.
    pub fn status(&self) -> &PmQosStatus {
        &self.status
    }

    /// Returns `true` when the PM QoS file handle is actively held open.
    pub fn is_active(&self) -> bool {
        self.file.is_some() && matches!(self.status, PmQosStatus::Active { .. })
    }

    /// Active latency target in microseconds, if held.
    pub fn latency_us(&self) -> Option<i32> {
        match self.status {
            PmQosStatus::Active { latency_us, .. } => Some(latency_us),
            _ => None,
        }
    }

    /// Underlying Unix file descriptor while active (primarily for diagnostics/tests).
    #[cfg(unix)]
    pub fn raw_fd(&self) -> Option<std::os::fd::RawFd> {
        use std::os::fd::AsRawFd;
        self.file.as_ref().map(|f| f.as_raw_fd())
    }
}

/// Parses an environment variable string for `DSV4_PM_QOS_US`.
///
/// - Empty/whitespace -> `Ok(Some(DEFAULT_PM_QOS_US))`
/// - `"off" | "false" | "disable" | "disabled" | "none"` (case-insensitive) or `< 0` -> `Ok(None)`
/// - Non-negative integer `i32` (`>= 0`, including `0`) -> `Ok(Some(v))`
pub fn parse_pm_qos_env(raw: &str) -> std::result::Result<Option<i32>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Some(DEFAULT_PM_QOS_US));
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "off" | "false" | "disable" | "disabled" | "none" => return Ok(None),
        _ => {}
    }
    let val = trimmed
        .parse::<i32>()
        .map_err(|_| format!("invalid {PM_QOS_ENV_VAR}={trimmed:?} (expected i32 microseconds or 'off')"))?;
    if val < 0 {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

/// Resolves effective PM QoS microsecond target from CLI override + env var + default.
pub fn resolve_latency_us(
    cli_us: Option<i32>,
    env_raw: Option<&str>,
) -> std::result::Result<Option<i32>, String> {
    if let Some(us) = cli_us {
        return Ok(if us < 0 { None } else { Some(us) });
    }
    if let Some(raw) = env_raw {
        return parse_pm_qos_env(raw);
    }
    Ok(Some(DEFAULT_PM_QOS_US))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static UNIQUE_SEQ: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_path(tag: &str) -> PathBuf {
        let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("dsv4_pm_qos_{tag}_{}_{seq}.bin", std::process::id()))
    }

    #[test]
    fn pm_qos_guard_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PmQosGuard>();
        assert_send_sync::<PmQosStatus>();
    }

    #[test]
    fn pm_qos_writes_4byte_le_i32_and_holds_fd_until_drop() {
        let path = unique_temp_path("active");
        fs::write(&path, []).unwrap();

        let guard = PmQosGuard::acquire_at_path(&path, DEFAULT_PM_QOS_US);
        assert!(guard.is_active());
        assert_eq!(guard.latency_us(), Some(20));
        assert_eq!(
            guard.status(),
            &PmQosStatus::Active {
                latency_us: 20,
                path: path.clone()
            }
        );

        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes, 20i32.to_le_bytes());

        #[cfg(unix)]
        let fd = {
            let fd = guard.raw_fd().expect("active guard must hold open fd");
            assert!(unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0, "fd must stay open while guard lives");
            fd
        };

        drop(guard);

        #[cfg(unix)]
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_GETFD) },
            -1,
            "fd must be closed immediately on PmQosGuard drop"
        );

        // Zero microseconds is a valid active PM QoS target (poll-only).
        let guard0 = PmQosGuard::acquire_at_path(&path, 0);
        assert!(guard0.is_active());
        assert_eq!(guard0.latency_us(), Some(0));
        assert_eq!(fs::read(&path).unwrap(), 0i32.to_le_bytes());
        drop(guard0);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn pm_qos_missing_readonly_and_disabled_paths() {
        let missing = unique_temp_path("does_not_exist");
        let _ = fs::remove_file(&missing);
        let g_missing = PmQosGuard::acquire_at_path(&missing, 20);
        assert!(!g_missing.is_active());
        assert_eq!(g_missing.latency_us(), None);
        assert!(matches!(g_missing.status(), PmQosStatus::Unavailable { .. }));
        assert!(!missing.exists(), "must not create missing device file");

        let g_dis = PmQosGuard::acquire_at_path(&missing, -1);
        assert!(!g_dis.is_active());
        assert_eq!(g_dis.status(), &PmQosStatus::Disabled);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Only test permission-denied when not running as root (root bypasses mode 0444).
            if unsafe { libc::geteuid() } != 0 {
                let ro = unique_temp_path("readonly");
                fs::write(&ro, []).unwrap();
                fs::set_permissions(&ro, fs::Permissions::from_mode(0o444)).unwrap();
                let g_ro = PmQosGuard::acquire_at_path(&ro, 20);
                assert!(!g_ro.is_active());
                assert!(matches!(g_ro.status(), PmQosStatus::Unavailable { .. }));
                let _ = fs::set_permissions(&ro, fs::Permissions::from_mode(0o644));
                let _ = fs::remove_file(&ro);
            }
        }
    }

    #[test]
    fn pm_qos_env_parsing_and_precedence() {
        assert_eq!(parse_pm_qos_env(""), Ok(Some(DEFAULT_PM_QOS_US)));
        assert_eq!(parse_pm_qos_env("  15  "), Ok(Some(15)));
        assert_eq!(parse_pm_qos_env("0"), Ok(Some(0)));
        assert_eq!(parse_pm_qos_env("-1"), Ok(None));
        assert_eq!(parse_pm_qos_env("off"), Ok(None));
        assert_eq!(parse_pm_qos_env("FALSE"), Ok(None));
        assert_eq!(parse_pm_qos_env("disabled"), Ok(None));
        assert_eq!(parse_pm_qos_env("none"), Ok(None));
        assert!(parse_pm_qos_env("twenty").is_err());

        // CLI takes precedence over env, env takes precedence over default.
        assert_eq!(resolve_latency_us(Some(10), Some("30")), Ok(Some(10)));
        assert_eq!(resolve_latency_us(Some(-1), Some("30")), Ok(None));
        assert_eq!(resolve_latency_us(Some(0), Some("off")), Ok(Some(0)));
        assert_eq!(resolve_latency_us(None, Some("12")), Ok(Some(12)));
        assert_eq!(resolve_latency_us(None, Some("off")), Ok(None));
        assert_eq!(resolve_latency_us(None, None), Ok(Some(DEFAULT_PM_QOS_US)));
    }
}
