// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

const MAGIC: [u8; 4] = *b"DSV4";
const OP_EXCHANGE: u8 = 1;
const OP_BARRIER: u8 = 2;
const OP_QUIESCE_REQ: u8 = 3;
const OP_QUIESCE_COMMIT: u8 = 4;
const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

fn comm_err(op: &str, reason: impl Into<String>) -> EngineError {
    EngineError::Comm {
        op: op.to_owned(),
        reason: reason.into(),
    }
}

fn io_err(op: &str, err: std::io::Error) -> EngineError {
    comm_err(op, err.to_string())
}

fn read_u32_le(cursor: &mut &[u8], op: &str, label: &str) -> Result<u32> {
    if cursor.len() < 4 {
        return Err(comm_err(op, format!("truncated {label}")));
    }
    let (head, rest) = cursor.split_at(4);
    *cursor = rest;
    Ok(u32::from_le_bytes(head.try_into().unwrap()))
}

fn configure_socket(stream: &TcpStream, timeout: Duration) -> Result<()> {
    stream.set_nonblocking(false).map_err(|e| io_err("set_blocking", e))?;
    stream.set_nodelay(true).map_err(|e| io_err("set_nodelay", e))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    Ok(())
}

fn write_frame(stream: &mut TcpStream, tag: u8, payload: &[u8]) -> Result<()> {
    let mut hdr = [0u8; 9];
    hdr[0..4].copy_from_slice(&MAGIC);
    hdr[4] = tag;
    hdr[5..9].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr).map_err(|e| io_err("tcp_write_hdr", e))?;
    if !payload.is_empty() {
        stream.write_all(payload).map_err(|e| io_err("tcp_write_body", e))?;
    }
    stream.flush().map_err(|e| io_err("tcp_flush", e))
}

fn read_frame(stream: &mut TcpStream, expected_tag: u8) -> Result<Vec<u8>> {
    let mut hdr = [0u8; 9];
    stream.read_exact(&mut hdr).map_err(|e| io_err("tcp_read_hdr", e))?;
    if hdr[0..4] != MAGIC {
        return Err(comm_err("tcp_read_hdr", "invalid rendezvous magic"));
    }
    if hdr[4] != expected_tag {
        return Err(comm_err(
            "tcp_read_hdr",
            format!("unexpected rendezvous frame tag {} != {expected_tag}", hdr[4]),
        ));
    }
    let len = u32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(comm_err(
            "tcp_read_body",
            format!("oversized rendezvous frame {len} bytes"),
        ));
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut buf).map_err(|e| io_err("tcp_read_body", e))?;
    }
    Ok(buf)
}

fn accept_peers(addr: &str, world_size: usize, timeout: Duration) -> Result<Vec<TcpStream>> {
    let listener = TcpListener::bind(addr).map_err(|e| comm_err("rendezvous_bind", format!("bind {addr}: {e}")))?;
    listener.set_nonblocking(true).map_err(|e| io_err("rendezvous_nonblock", e))?;

    let deadline = Instant::now() + timeout;
    let mut ordered: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();
    let mut connected = 1usize;

    while connected < world_size {
        if Instant::now() >= deadline {
            return Err(comm_err(
                "rendezvous_accept",
                format!(
                    "timed out waiting for {} peers on {addr} (connected {connected}/{world_size})",
                    world_size - connected
                ),
            ));
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                configure_socket(&stream, timeout)?;
                let hello = read_frame(&mut stream, OP_EXCHANGE)?;
                let mut cursor = hello.as_slice();
                let peer_rank = read_u32_le(&mut cursor, "rendezvous_hello", "rank hello")? as usize;
                if !cursor.is_empty() || peer_rank == 0 || peer_rank >= world_size || ordered[peer_rank].is_some() {
                    return Err(comm_err(
                        "rendezvous_hello",
                        format!("invalid or duplicate peer rank {peer_rank}"),
                    ));
                }
                ordered[peer_rank] = Some(stream);
                connected += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(io_err("rendezvous_accept", e)),
        }
    }

    Ok(ordered.into_iter().skip(1).map(|s| s.expect("peer slot populated")).collect())
}

fn connect_to_root(addr: &str, rank: usize, timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    let mut stream = loop {
        match TcpStream::connect(addr) {
            Ok(s) => break s,
            Err(_e) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(comm_err("rendezvous_connect", format!("rank {rank} connect to {addr}: {e}"))),
        }
    };
    configure_socket(&stream, timeout)?;
    write_frame(&mut stream, OP_EXCHANGE, &(rank as u32).to_le_bytes())?;
    Ok(stream)
}

fn pack_items(items: &[Vec<u8>]) -> Vec<u8> {
    let total_bytes: usize = 4 + items.iter().map(|it| 4 + it.len()).sum::<usize>();
    let mut packed = Vec::with_capacity(total_bytes);
    packed.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        packed.extend_from_slice(&(item.len() as u32).to_le_bytes());
        packed.extend_from_slice(item);
    }
    packed
}

fn unpack_items(packed: &[u8], expected_count: usize) -> Result<Vec<Vec<u8>>> {
    let op = "rendezvous_all_gather";
    let mut cursor = packed;
    let count = read_u32_le(&mut cursor, op, "packed payload")? as usize;
    if count != expected_count {
        return Err(comm_err(op, format!("count mismatch {count} != {expected_count}")));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = read_u32_le(&mut cursor, op, "item header")? as usize;
        if cursor.len() < len {
            return Err(comm_err(op, "truncated item body"));
        }
        let (body, rest) = cursor.split_at(len);
        out.push(body.to_vec());
        cursor = rest;
    }
    Ok(out)
}

/// Persistent TCP control plane established at startup via a caller-provided
/// rendezvous address (`host:port`, never hardcoded). Used for QP metadata
/// exchange, startup collective verdicts, and quiescent RDMA proxy parking.
pub struct RendezvousControl {
    world_size: usize,
    rank: usize,
    /// Rank 0 holds connections to ranks 1..world; followers hold 1 connection to rank 0.
    peers: Vec<TcpStream>,
}

impl RendezvousControl {
    pub fn connect(addr: &str, world_size: usize, rank: usize, timeout: Duration) -> Result<Self> {
        if world_size < 2 || rank >= world_size {
            return Err(EngineError::Topology {
                tp_size: world_size,
                tp_rank: rank,
                reason: "rendezvous requires world_size >= 2 and rank < world_size".to_owned(),
            });
        }
        let peers = if rank == 0 {
            accept_peers(addr, world_size, timeout)?
        } else {
            vec![connect_to_root(addr, rank, timeout)?]
        };
        Ok(Self { world_size, rank, peers })
    }

    /// All-gather arbitrary byte payloads across all ranks in rank order.
    pub fn all_gather_bytes(&mut self, local: &[u8]) -> Result<Vec<Vec<u8>>> {
        if self.rank == 0 {
            let mut all = Vec::with_capacity(self.world_size);
            all.push(local.to_vec());
            for peer in &mut self.peers {
                all.push(read_frame(peer, OP_EXCHANGE)?);
            }
            let packed = pack_items(&all);
            for peer in &mut self.peers {
                write_frame(peer, OP_EXCHANGE, &packed)?;
            }
            Ok(all)
        } else {
            let root = &mut self.peers[0];
            write_frame(root, OP_EXCHANGE, local)?;
            let packed = read_frame(root, OP_EXCHANGE)?;
            unpack_items(&packed, self.world_size)
        }
    }

    /// Collective status barrier: every rank submits `Ok(())` or `Err(msg)`.
    /// If ANY rank fails, ALL ranks return a combined error.
    pub fn collective_verdict(&mut self, op: &str, local_err: Option<&str>) -> Result<()> {
        let all = self.all_gather_bytes(local_err.unwrap_or("").as_bytes())?;
        let failures: Vec<String> = all
            .iter()
            .enumerate()
            .filter(|(_, msg)| !msg.is_empty())
            .map(|(r, msg)| format!("rank {r}: {}", String::from_utf8_lossy(msg)))
            .collect();
        if failures.is_empty() {
            Ok(())
        } else {
            Err(comm_err(op, failures.join("; ")))
        }
    }

    /// Lightweight all-rank TCP barrier over the control plane.
    pub fn barrier(&mut self) -> Result<()> {
        if self.rank == 0 {
            for peer in &mut self.peers {
                read_frame(peer, OP_BARRIER)?;
            }
            for peer in &mut self.peers {
                write_frame(peer, OP_BARRIER, &[])?;
            }
        } else {
            let root = &mut self.peers[0];
            write_frame(root, OP_BARRIER, &[])?;
            read_frame(root, OP_BARRIER)?;
        }
        Ok(())
    }

    /// Worldwide quiescence barrier before parking RDMA proxies on Linux futex:
    /// Rank 0 sends quiesce request, waits for every follower's GPU-drained ack,
    /// then sends commit so no rank parks while another still requires it.
    pub fn quiescent_park_barrier(&mut self, sync_local_gpu: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.rank == 0 {
            sync_local_gpu()?;
            for peer in &mut self.peers {
                write_frame(peer, OP_QUIESCE_REQ, &[])?;
            }
            for peer in &mut self.peers {
                read_frame(peer, OP_BARRIER)?;
            }
            for peer in &mut self.peers {
                write_frame(peer, OP_QUIESCE_COMMIT, &[])?;
            }
        } else {
            let root = &mut self.peers[0];
            read_frame(root, OP_QUIESCE_REQ)?;
            sync_local_gpu()?;
            write_frame(root, OP_BARRIER, &[])?;
            read_frame(root, OP_QUIESCE_COMMIT)?;
        }
        Ok(())
    }
}
