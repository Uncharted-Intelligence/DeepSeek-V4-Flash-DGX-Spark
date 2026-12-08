// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! TCP rendezvous TP control channel with optional RDMA host-control fast path.

use super::wire::{
    BlockTableDeltaCache, TpFrame, TpFrameRef, decode_tp_frame_binary, encode_tp_frame_ref,
};
use super::{DraftSeqInput, StepPlan, TpControlChannel};
use dsv4_core::{EngineError, Result};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

struct TcpRendezvousState {
    peers: Vec<TcpStream>,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
    bt_cache: BlockTableDeltaCache,
}

impl TcpRendezvousState {
    fn new(peers: Vec<TcpStream>) -> Self {
        Self {
            peers,
            tx_buf: Vec::with_capacity(4096),
            rx_buf: Vec::with_capacity(4096),
            bt_cache: BlockTableDeltaCache::new(),
        }
    }
}

/// TCP rendezvous TP control channel (`--rendezvous <host:port>`, zero hardcoded addresses).
///
/// Uses compact little-endian binary wire framing with lockstep delta `block_table` encoding
/// and reusable `tx_buf`/`rx_buf` buffers (single `write_all` syscall per frame, zero `serde_json`
/// overhead on the decode hot path).
pub struct TcpRendezvousChannel {
    tp_size: usize,
    tp_rank: usize,
    state: Mutex<TcpRendezvousState>,
    roce_ctrl: OnceLock<Arc<dsv4_comm::RoceOneshotComm>>,
    hctrl_seq: AtomicU32,
}

/// 4-byte framing magic prefix (`"DSV4"`) guarding TCP rendezvous frames against protocol desync.
pub const TP_FRAME_MAGIC: [u8; 4] = *b"DSV4";
/// Hard upper bound (`64 MiB`) on a single TP control-plane frame to prevent OOM on malformed headers.
pub const MAX_TP_FRAME_BYTES: usize = 64 * 1024 * 1024;

impl TcpRendezvousChannel {
    pub fn connect(tp_size: usize, tp_rank: usize, rendezvous_addr: &str) -> Result<Self> {
        if tp_size <= 1 {
            return Ok(Self::with_peers(1, 0, Vec::new()));
        }
        if tp_rank >= tp_size {
            return Err(EngineError::Topology {
                tp_size,
                tp_rank,
                reason: "tp_rank >= tp_size".to_owned(),
            });
        }

        let peers = if tp_rank == 0 {
            Self::accept_workers(tp_size, rendezvous_addr)?
        } else {
            vec![Self::connect_worker(rendezvous_addr)?]
        };
        Ok(Self::with_peers(tp_size, tp_rank, peers))
    }

    fn with_peers(tp_size: usize, tp_rank: usize, peers: Vec<TcpStream>) -> Self {
        Self {
            tp_size,
            tp_rank,
            state: Mutex::new(TcpRendezvousState::new(peers)),
            roce_ctrl: OnceLock::new(),
            hctrl_seq: AtomicU32::new(1),
        }
    }

    fn accept_workers(tp_size: usize, rendezvous_addr: &str) -> Result<Vec<TcpStream>> {
        let listener = TcpListener::bind(rendezvous_addr).map_err(|e| EngineError::Comm {
            op: "tcp_rendezvous_bind".to_owned(),
            reason: format!("{rendezvous_addr}: {e}"),
        })?;
        let mut peers = Vec::with_capacity(tp_size - 1);
        for _ in 1..tp_size {
            let (stream, _) = listener.accept().map_err(|e| EngineError::Comm {
                op: "tcp_rendezvous_accept".to_owned(),
                reason: e.to_string(),
            })?;
            let _ = stream.set_nodelay(true);
            peers.push(stream);
        }
        Ok(peers)
    }

    fn connect_worker(rendezvous_addr: &str) -> Result<TcpStream> {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            match TcpStream::connect(rendezvous_addr) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    return Ok(s);
                }
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    return Err(EngineError::Comm {
                        op: "tcp_rendezvous_connect".to_owned(),
                        reason: format!("{rendezvous_addr}: {e}"),
                    });
                }
            }
        }
    }

    pub fn attach_roce_ctrl(&self, comm: Arc<dsv4_comm::RoceOneshotComm>) {
        let enabled = std::env::var("DSV4_ROCE_CTRL")
            .map(|v| v != "0")
            .unwrap_or(true);
        if enabled {
            let _ = self.roce_ctrl.set(comm);
        }
    }

    fn next_hctrl_seq(&self) -> u32 {
        loop {
            let cur = self.hctrl_seq.load(Ordering::Relaxed);
            let next = if cur == u32::MAX { 1 } else { cur + 1 };
            if self
                .hctrl_seq
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return cur;
            }
        }
    }

    fn encode_framed(
        tx_buf: &mut Vec<u8>,
        bt_cache: &mut BlockTableDeltaCache,
        frame: TpFrameRef<'_>,
    ) -> Result<()> {
        tx_buf.clear();
        tx_buf.extend_from_slice(&TP_FRAME_MAGIC);
        tx_buf.extend_from_slice(&0u32.to_le_bytes());
        encode_tp_frame_ref(frame, bt_cache, tx_buf)?;
        let payload_len = tx_buf.len() - 8;
        if payload_len > MAX_TP_FRAME_BYTES {
            return Err(EngineError::Comm {
                op: "tcp_write_frame".to_owned(),
                reason: format!(
                    "TP frame size {payload_len} exceeds MAX_TP_FRAME_BYTES ({MAX_TP_FRAME_BYTES})"
                ),
            });
        }
        tx_buf[4..8].copy_from_slice(&(payload_len as u32).to_le_bytes());
        Ok(())
    }

    fn read_frame(
        stream: &mut TcpStream,
        rx_buf: &mut Vec<u8>,
        bt_cache: &mut BlockTableDeltaCache,
    ) -> Result<TpFrame> {
        let mut header = [0u8; 8];
        stream.read_exact(&mut header).map_err(|e| EngineError::Comm {
            op: "tcp_read_frame_header".to_owned(),
            reason: e.to_string(),
        })?;
        if header[..4] != TP_FRAME_MAGIC {
            return Err(EngineError::Comm {
                op: "tcp_read_frame_magic".to_owned(),
                reason: format!(
                    "invalid TP frame magic {:?}, expected {:?}",
                    &header[..4],
                    TP_FRAME_MAGIC
                ),
            });
        }
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if len > MAX_TP_FRAME_BYTES {
            return Err(EngineError::Comm {
                op: "tcp_read_frame_len".to_owned(),
                reason: format!(
                    "TP frame length {len} exceeds MAX_TP_FRAME_BYTES ({MAX_TP_FRAME_BYTES})"
                ),
            });
        }
        rx_buf.resize(len, 0);
        stream.read_exact(rx_buf).map_err(|e| EngineError::Comm {
            op: "tcp_read_frame_body".to_owned(),
            reason: e.to_string(),
        })?;
        decode_tp_frame_binary(rx_buf, bt_cache)
    }

    fn write_all_peers(peers: &mut [TcpStream], buf: &[u8]) -> Result<()> {
        for peer in peers.iter_mut() {
            peer.write_all(buf).map_err(|e| EngineError::Comm {
                op: "tcp_write_frame".to_owned(),
                reason: e.to_string(),
            })?;
        }
        Ok(())
    }

    fn check_peer_alive(peer: &mut TcpStream) -> Result<()> {
        let _ = peer.set_nonblocking(true);
        let mut b = [0u8; 1];
        let peek = peer.peek(&mut b);
        let _ = peer.set_nonblocking(false);
        match peek {
            Ok(0) => Err(EngineError::Comm {
                op: "tcp_peer_eof".to_owned(),
                reason: "rank 0 disconnected while waiting for RDMA control frame".to_owned(),
            }),
            Err(e) if e.kind() != std::io::ErrorKind::WouldBlock => Err(EngineError::Comm {
                op: "tcp_peer_eof".to_owned(),
                reason: e.to_string(),
            }),
            _ => Ok(()),
        }
    }

    fn poll_roce_or_tcp(
        roce: &dsv4_comm::RoceOneshotComm,
        seq: u32,
        peer: &mut TcpStream,
        rx_buf: &mut Vec<u8>,
        bt_cache: &mut BlockTableDeltaCache,
    ) -> Result<TpFrame> {
        static SPIN_MS: OnceLock<u64> = OnceLock::new();
        let spin_ms = *SPIN_MS.get_or_init(|| {
            std::env::var("DSV4_ROCE_CTRL_SPIN_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(500)
        });
        let spin_dur = Duration::from_millis(spin_ms);
        let spin_start = Instant::now();
        let mut spins: u32 = 0;
        let mut hot = spin_ms > 0;
        let mut sleeps: u32 = 0;
        loop {
            match roce.host_ctrl_try_recv(seq, rx_buf)? {
                Some(true) => return decode_tp_frame_binary(rx_buf, bt_cache),
                Some(false) => return Self::read_frame(peer, rx_buf, bt_cache),
                None if hot => {
                    std::hint::spin_loop();
                    spins = spins.wrapping_add(1);
                    if (spins & 4095) == 0 && spin_start.elapsed() >= spin_dur {
                        hot = false;
                    }
                }
                None => {
                    std::thread::sleep(Duration::from_micros(200));
                    sleeps = sleeps.wrapping_add(1);
                    if (sleeps & 1023) == 0 {
                        Self::check_peer_alive(peer)?;
                    }
                }
            }
        }
    }

    fn send_all(&self, frame: TpFrameRef<'_>) -> Result<()> {
        let mut state = self.state.lock().map_err(|_| EngineError::Comm {
            op: "tcp_send_all".to_owned(),
            reason: "mutex poisoned".to_owned(),
        })?;
        let TcpRendezvousState {
            peers,
            tx_buf,
            bt_cache,
            ..
        } = &mut *state;
        Self::encode_framed(tx_buf, bt_cache, frame)?;
        if let Some(roce) = self.roce_ctrl.get() {
            let seq = self.next_hctrl_seq();
            let payload = &tx_buf[8..];
            if payload.len() <= dsv4_comm::ROCE_HCTRL_SLOT_BYTES {
                roce.host_ctrl_send(seq, Some(payload))?;
                return Ok(());
            }
            roce.host_ctrl_send(seq, None)?;
        }
        Self::write_all_peers(peers, tx_buf)
    }

    fn recv_one(&self) -> Result<TpFrame> {
        let mut state = self.state.lock().map_err(|_| EngineError::Comm {
            op: "tcp_recv_one".to_owned(),
            reason: "mutex poisoned".to_owned(),
        })?;
        let TcpRendezvousState {
            peers,
            rx_buf,
            bt_cache,
            ..
        } = &mut *state;
        if let Some(roce) = self.roce_ctrl.get() {
            let seq = self.next_hctrl_seq();
            return Self::poll_roce_or_tcp(roce, seq, &mut peers[0], rx_buf, bt_cache);
        }
        Self::read_frame(&mut peers[0], rx_buf, bt_cache)
    }
}

impl TpControlChannel for TcpRendezvousChannel {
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
            self.send_all(TpFrameRef::StepPlan(plan))?;
            Ok(plan.cloned())
        } else {
            match self.recv_one()? {
                TpFrame::StepPlan(p) => Ok(p),
                other => Err(EngineError::Comm {
                    op: "tcp_broadcast_step_plan".to_owned(),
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
            self.send_all(TpFrameRef::DraftReqs(local_num_reqs))?;
            Ok(local_num_reqs)
        } else {
            match self.recv_one()? {
                TpFrame::DraftReqs(n) => Ok(n),
                other => Err(EngineError::Comm {
                    op: "tcp_broadcast_draft_reqs".to_owned(),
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
            self.send_all(TpFrameRef::DraftPlan(local_plan))?;
            Ok(local_plan.to_vec())
        } else {
            match self.recv_one()? {
                TpFrame::DraftPlan(p) => Ok(p),
                other => Err(EngineError::Comm {
                    op: "tcp_broadcast_draft_plan".to_owned(),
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
            self.send_all(TpFrameRef::Caps(local_caps))?;
            Ok((local_caps.to_vec(), 0))
        } else {
            match self.recv_one()? {
                TpFrame::Caps(agreed) => {
                    let mismatches = local_caps
                        .iter()
                        .zip(agreed.iter())
                        .filter(|(a, b)| a != b)
                        .count() as u64;
                    Ok((agreed, mismatches))
                }
                other => Err(EngineError::Comm {
                    op: "tcp_broadcast_caps".to_owned(),
                    reason: format!("protocol desync: expected Caps frame, got {other:?}"),
                }),
            }
        }
    }

    fn sync_min_usize(&self, local_val: usize) -> Result<usize> {
        if self.tp_size == 1 {
            return Ok(local_val);
        }
        let mut state = self.state.lock().map_err(|_| EngineError::Comm {
            op: "tcp_sync_min_usize".to_owned(),
            reason: "mutex poisoned".to_owned(),
        })?;
        let TcpRendezvousState {
            peers,
            tx_buf,
            rx_buf,
            bt_cache,
        } = &mut *state;
        if self.tp_rank == 0 {
            let mut min_val = local_val;
            for peer in peers.iter_mut() {
                match Self::read_frame(peer, rx_buf, bt_cache)? {
                    TpFrame::SyncScalarUp(v) => min_val = min_val.min(v),
                    other => {
                        return Err(EngineError::Comm {
                            op: "tcp_sync_min_usize".to_owned(),
                            reason: format!(
                                "protocol desync: expected SyncScalarUp frame, got {other:?}"
                            ),
                        });
                    }
                }
            }
            Self::encode_framed(tx_buf, bt_cache, TpFrameRef::SyncScalarDown(min_val))?;
            Self::write_all_peers(peers, tx_buf)?;
            Ok(min_val)
        } else {
            Self::encode_framed(tx_buf, bt_cache, TpFrameRef::SyncScalarUp(local_val))?;
            Self::write_all_peers(&mut peers[0..1], tx_buf)?;
            match Self::read_frame(&mut peers[0], rx_buf, bt_cache)? {
                TpFrame::SyncScalarDown(agreed) => Ok(agreed),
                other => Err(EngineError::Comm {
                    op: "tcp_sync_min_usize".to_owned(),
                    reason: format!(
                        "protocol desync: expected SyncScalarDown frame, got {other:?}"
                    ),
                }),
            }
        }
    }
}
