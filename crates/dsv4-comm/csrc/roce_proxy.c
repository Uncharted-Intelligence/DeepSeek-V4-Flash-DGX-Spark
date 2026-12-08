// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
//
// Derived from local-inference-lab/b12x (`b12x/comm/roce/_roce_proxy.c`,
// commit b58f34eaf978277621efced6678e6713fd7122e4, Apache-2.0).
// Modified by Uncharted Intelligence for dsv4-comm dual-rail RC QP striping,
// host-control mailbox channels, Cortex-X925 core pinning, and Linux futex
// quiescent parking (see `../../../NOTICE`).
//
// Dual-rail libibverbs RDMA proxy for dsv4-comm one-shot RoCE collectives
// (following b12x / RoCEnante's memory protocol, Apache-2.0; see `../../../NOTICE`).
//
// Each rank owns one pinned UVA host memory region laid out as:
//   recv[world][4][slot_bytes]        peer RDMA-written payloads
//   flag[world][4][2][128B]           per-peer, per-slot, per-HCA 4B seq flags
//   send[4][slot_bytes]               staged by the local GPU one-shot / pipelined kernel
//   ctrl[128B]                        {seq, last_nbytes, err_seq, missing_peer,
//                                      rsv4, rsv5, missing_hca, rsv7,
//                                      slot0_nbytes, slot1_nbytes, slot2_nbytes, slot3_nbytes}
//
// Each HCA rail receives an even 16B-aligned stripe of send[slot], followed by
// an inline 4B RDMA write of `seq` on the same RC QP so the flag cannot pass
// its payload. Supports Cortex-X925 core pinning and explicit Linux futex
// quiescent parking.

#define _GNU_SOURCE
#include <errno.h>
#include <infiniband/verbs.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define DSV4_ROCE_MAX_PEERS 16
#define DSV4_ROCE_MAX_HCAS 2
#define DSV4_ROCE_SLOTS 4
#define DSV4_ROCE_SLOT_MASK (DSV4_ROCE_SLOTS - 1u)
#define DSV4_ROCE_FLAG_STRIDE 128
#define DSV4_ROCE_HCTRL_SLOTS 8u
#define DSV4_ROCE_HCTRL_SLOT_MASK (DSV4_ROCE_HCTRL_SLOTS - 1u)
#define DSV4_ROCE_HCTRL_SLOT_BYTES 65536u
#define DSV4_ROCE_HCTRL_FALLBACK_LEN 0xFFFFFFFFu
#define DSV4_ROCE_PORT 1
#define DSV4_ROCE_SEND_DEPTH 256
#define DSV4_ROCE_SIGNAL_INTERVAL 16
#define DSV4_ROCE_ABI_VERSION 5
// Keep the proxy hot across sub-millisecond inter-collective gaps inside graphs.
#define DSV4_ROCE_IDLE_SPINS 20000000ULL

#define DSV4_PARK_ACTIVE 0
#define DSV4_PARK_REQUESTED 1
#define DSV4_PARK_SLEEPING 2

typedef struct {
    uint64_t region_addr;
    uint32_t rkey[DSV4_ROCE_MAX_HCAS];
    uint16_t lid[DSV4_ROCE_MAX_HCAS];
    uint8_t gid[DSV4_ROCE_MAX_HCAS][16];
    uint32_t mtu[DSV4_ROCE_MAX_HCAS];
    uint32_t qp_num[DSV4_ROCE_MAX_HCAS][DSV4_ROCE_MAX_PEERS];
} dsv4_roce_blob_t;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_mr *mr;
    struct ibv_cq *cq;
    struct ibv_qp *qp[DSV4_ROCE_MAX_PEERS];
    uint32_t outstanding[DSV4_ROCE_MAX_PEERS];
    uint32_t unsignaled[DSV4_ROCE_MAX_PEERS];
    uint32_t signaled_outstanding[DSV4_ROCE_MAX_PEERS];
    uint32_t max_inline_data;
    _Atomic uint64_t writes_completed;
    _Atomic uint64_t bytes_posted;
    union ibv_gid gid;
    uint16_t lid;
    enum ibv_mtu mtu;
} dsv4_roce_hca_t;

typedef struct {
    int world;
    int rank;
    int n_hca;
    int gid_index;
    int pinned_cpu; // < 0 means unpinned
    dsv4_roce_hca_t hca[DSV4_ROCE_MAX_HCAS];
    uint8_t *region;
    size_t region_bytes;
    size_t slot_bytes;
    size_t recv_off;
    size_t flag_off;
    size_t send_off;
    size_t ctrl_off;
    size_t hctrl_recv_off;
    size_t hctrl_flag_off;
    size_t hctrl_send_off;
    size_t hctrl_db_off;
    int started;
    uint64_t peer_addr[DSV4_ROCE_MAX_PEERS];
    uint32_t peer_rkey[DSV4_ROCE_MAX_HCAS][DSV4_ROCE_MAX_PEERS];
    pthread_t thread;
    atomic_int running;
    atomic_int failed;
    // Futex-backed quiescent parking word (DSV4_PARK_*).
    _Atomic uint32_t park_state;
    _Atomic uint32_t last_seq;
    _Atomic uint32_t last_hctrl_seq;
    _Atomic uint64_t ops_posted;
    _Atomic uint64_t writes_completed;
    char err[512];
} dsv4_roce_ctx_t;

void dsv4_roce_destroy(dsv4_roce_ctx_t *c);

static void set_err(dsv4_roce_ctx_t *c, const char *what, int e) {
    snprintf(c->err, sizeof(c->err), "%s: %s", what, e ? strerror(e) : "failed");
}

static long futex_wait(_Atomic uint32_t *addr, uint32_t expected) {
    return syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
}

static long futex_wake_all(_Atomic uint32_t *addr) {
    return syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, INT32_MAX, NULL, NULL, 0);
}

int dsv4_roce_abi_version(void) { return DSV4_ROCE_ABI_VERSION; }

uint64_t dsv4_roce_blob_bytes(void) { return (uint64_t)sizeof(dsv4_roce_blob_t); }

int dsv4_roce_layout(int world, uint64_t slot_bytes, uint64_t *out) {
    if (world < 2 || world > DSV4_ROCE_MAX_PEERS || slot_bytes == 0 || (slot_bytes % 4096) != 0) {
        return -1;
    }
    uint64_t recv_bytes, flag_bytes, send_bytes, send_off, ctrl_off, hctrl_base, hctrl_bytes, total;
    if (slot_bytes > ((uint64_t)1 << 40) ||
        __builtin_mul_overflow((uint64_t)world * DSV4_ROCE_SLOTS, slot_bytes, &recv_bytes) ||
        __builtin_mul_overflow((uint64_t)world * DSV4_ROCE_SLOTS * DSV4_ROCE_MAX_HCAS,
                               (uint64_t)DSV4_ROCE_FLAG_STRIDE, &flag_bytes) ||
        __builtin_mul_overflow((uint64_t)DSV4_ROCE_SLOTS, slot_bytes, &send_bytes) ||
        __builtin_add_overflow(recv_bytes, flag_bytes, &send_off) ||
        __builtin_add_overflow(send_off, send_bytes, &ctrl_off) ||
        __builtin_add_overflow(ctrl_off, (uint64_t)DSV4_ROCE_FLAG_STRIDE, &hctrl_base)) {
        return -1;
    }
    hctrl_bytes = (uint64_t)DSV4_ROCE_HCTRL_SLOTS * DSV4_ROCE_HCTRL_SLOT_BYTES * 2ULL +
                  (uint64_t)DSV4_ROCE_HCTRL_SLOTS * DSV4_ROCE_FLAG_STRIDE +
                  (uint64_t)DSV4_ROCE_FLAG_STRIDE;
    if (__builtin_add_overflow(hctrl_base, hctrl_bytes, &total)) {
        return -1;
    }
    out[0] = 0;          // recv_off
    out[1] = recv_bytes; // flag_off
    out[2] = send_off;
    out[3] = ctrl_off;
    out[4] = total;
    out[5] = DSV4_ROCE_FLAG_STRIDE;
    out[6] = DSV4_ROCE_SLOTS;
    return 0;
}

static struct ibv_device *find_ib_device(dsv4_roce_ctx_t *c, struct ibv_device **list, int num,
                                         const char *name) {
    for (int i = 0; i < num; i++) {
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) {
            return list[i];
        }
    }
    snprintf(c->err, sizeof(c->err), "RDMA device %s not found", name);
    return NULL;
}

static int create_peer_qp(dsv4_roce_ctx_t *c, dsv4_roce_hca_t *hca, int peer) {
    struct ibv_qp_init_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.send_cq = hca->cq;
    attr.recv_cq = hca->cq;
    attr.qp_type = IBV_QPT_RC;
    attr.cap.max_send_wr = DSV4_ROCE_SEND_DEPTH;
    attr.cap.max_recv_wr = 1;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    attr.cap.max_inline_data = 256;

    struct ibv_qp *qp = ibv_create_qp(hca->pd, &attr);
    if (qp == NULL) {
        attr.cap.max_inline_data = 64;
        qp = ibv_create_qp(hca->pd, &attr);
    }
    if (qp == NULL) {
        set_err(c, "ibv_create_qp", errno);
        return -1;
    }
    hca->qp[peer] = qp;
    if (attr.cap.max_inline_data < hca->max_inline_data) {
        hca->max_inline_data = attr.cap.max_inline_data;
    }

    struct ibv_qp_attr init;
    memset(&init, 0, sizeof(init));
    init.qp_state = IBV_QPS_INIT;
    init.pkey_index = 0;
    init.port_num = DSV4_ROCE_PORT;
    init.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    int rc = ibv_modify_qp(qp, &init,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        set_err(c, "ibv_modify_qp(INIT)", rc);
        return -1;
    }
    return 0;
}

static int open_hca(dsv4_roce_ctx_t *c, int h, const char *name) {
    int num = 0;
    struct ibv_device **list = ibv_get_device_list(&num);
    if (list == NULL) {
        set_err(c, "ibv_get_device_list", errno);
        return -1;
    }
    struct ibv_device *dev = find_ib_device(c, list, num, name);
    if (dev == NULL) {
        ibv_free_device_list(list);
        return -1;
    }
    dsv4_roce_hca_t *hca = &c->hca[h];
    hca->ctx = ibv_open_device(dev);
    ibv_free_device_list(list);
    if (hca->ctx == NULL) {
        set_err(c, "ibv_open_device", errno);
        return -1;
    }

    struct ibv_port_attr port;
    if (ibv_query_port(hca->ctx, DSV4_ROCE_PORT, &port) != 0) {
        set_err(c, "ibv_query_port", errno);
        return -1;
    }
    if (port.state != IBV_PORT_ACTIVE) {
        snprintf(c->err, sizeof(c->err), "RDMA device %s port %d is not active", name, DSV4_ROCE_PORT);
        return -1;
    }
    hca->lid = port.lid;
    hca->mtu = port.active_mtu;
    if (ibv_query_gid(hca->ctx, DSV4_ROCE_PORT, c->gid_index, &hca->gid) != 0) {
        set_err(c, "ibv_query_gid", errno);
        return -1;
    }

    hca->pd = ibv_alloc_pd(hca->ctx);
    if (hca->pd == NULL) {
        set_err(c, "ibv_alloc_pd", errno);
        return -1;
    }
    hca->mr = ibv_reg_mr(hca->pd, c->region, c->region_bytes,
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (hca->mr == NULL) {
        set_err(c, "ibv_reg_mr(pinned region)", errno);
        return -1;
    }
    hca->cq = ibv_create_cq(hca->ctx, DSV4_ROCE_SEND_DEPTH * DSV4_ROCE_MAX_PEERS, NULL, NULL, 0);
    if (hca->cq == NULL) {
        set_err(c, "ibv_create_cq", errno);
        return -1;
    }
    hca->max_inline_data = 256;

    for (int p = 0; p < c->world; p++) {
        if (p != c->rank && create_peer_qp(c, hca, p) != 0) {
            return -1;
        }
    }
    return 0;
}

dsv4_roce_ctx_t *dsv4_roce_create(int world, int rank, const char *const *hca_names, int n_hca,
                                int gid_index, int pinned_cpu, void *region, uint64_t region_bytes,
                                uint64_t slot_bytes, char *err, uint64_t err_len) {
    uint64_t layout[7];
    if (dsv4_roce_layout(world, slot_bytes, layout) != 0 || layout[4] > region_bytes ||
        rank < 0 || rank >= world || n_hca < 1 || n_hca > DSV4_ROCE_MAX_HCAS) {
        snprintf(err, err_len, "invalid roce runtime geometry");
        return NULL;
    }
    dsv4_roce_ctx_t *c = calloc(1, sizeof(*c));
    if (c == NULL) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    c->world = world;
    c->rank = rank;
    c->n_hca = n_hca;
    c->gid_index = gid_index;
    c->pinned_cpu = pinned_cpu;
    c->region = (uint8_t *)region;
    c->region_bytes = region_bytes;
    c->slot_bytes = slot_bytes;
    c->recv_off = layout[0];
    c->flag_off = layout[1];
    c->send_off = layout[2];
    c->ctrl_off = layout[3];
    uint64_t hctrl_base = layout[3] + (uint64_t)DSV4_ROCE_FLAG_STRIDE;
    uint64_t hctrl_buf_bytes = (uint64_t)DSV4_ROCE_HCTRL_SLOTS * DSV4_ROCE_HCTRL_SLOT_BYTES;
    uint64_t hctrl_flag_bytes = (uint64_t)DSV4_ROCE_HCTRL_SLOTS * DSV4_ROCE_FLAG_STRIDE;
    c->hctrl_recv_off = hctrl_base;
    c->hctrl_flag_off = hctrl_base + hctrl_buf_bytes;
    c->hctrl_send_off = c->hctrl_flag_off + hctrl_flag_bytes;
    c->hctrl_db_off = c->hctrl_send_off + hctrl_buf_bytes;
    memset(c->region + c->hctrl_recv_off, 0, layout[4] - hctrl_base);
    atomic_store(&c->last_hctrl_seq, 0);
    atomic_store(&c->park_state, DSV4_PARK_ACTIVE);
    for (int h = 0; h < n_hca; h++) {
        if (open_hca(c, h, hca_names[h]) != 0) {
            snprintf(err, err_len, "%s", c->err);
            dsv4_roce_destroy(c);
            return NULL;
        }
    }
    return c;
}

int dsv4_roce_local_blob(dsv4_roce_ctx_t *c, void *out, uint64_t out_len) {
    if (out_len < sizeof(dsv4_roce_blob_t)) {
        return -1;
    }
    dsv4_roce_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    blob.region_addr = (uint64_t)(uintptr_t)c->region;
    for (int h = 0; h < c->n_hca; h++) {
        blob.rkey[h] = c->hca[h].mr->rkey;
        blob.lid[h] = c->hca[h].lid;
        blob.mtu[h] = (uint32_t)c->hca[h].mtu;
        memcpy(blob.gid[h], c->hca[h].gid.raw, 16);
        for (int p = 0; p < c->world; p++) {
            blob.qp_num[h][p] = (p == c->rank) ? 0 : c->hca[h].qp[p]->qp_num;
        }
    }
    memcpy(out, &blob, sizeof(blob));
    return 0;
}

static int connect_qp(dsv4_roce_ctx_t *c, int h, int p, const dsv4_roce_blob_t *peer) {
    dsv4_roce_hca_t *hca = &c->hca[h];
    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)(peer->mtu[h] < (uint32_t)hca->mtu ? peer->mtu[h] : (uint32_t)hca->mtu);
    rtr.dest_qp_num = peer->qp_num[h][c->rank];
    rtr.rq_psn = 0;
    rtr.max_dest_rd_atomic = 1;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.dlid = peer->lid[h];
    rtr.ah_attr.sl = 0;
    rtr.ah_attr.src_path_bits = 0;
    rtr.ah_attr.port_num = DSV4_ROCE_PORT;
    memcpy(rtr.ah_attr.grh.dgid.raw, peer->gid[h], 16);
    rtr.ah_attr.grh.sgid_index = (uint8_t)c->gid_index;
    rtr.ah_attr.grh.hop_limit = 64;
    rtr.ah_attr.grh.traffic_class = 0;
    rtr.ah_attr.grh.flow_label = 0;
    int rc = ibv_modify_qp(hca->qp[p], &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        set_err(c, "ibv_modify_qp(RTR)", rc);
        return -1;
    }
    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = 14;
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = 0;
    rts.max_rd_atomic = 1;
    rc = ibv_modify_qp(hca->qp[p], &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        set_err(c, "ibv_modify_qp(RTS)", rc);
        return -1;
    }
    return 0;
}

int dsv4_roce_connect(dsv4_roce_ctx_t *c, const void *blobs, uint64_t blobs_len) {
    if (blobs_len < sizeof(dsv4_roce_blob_t) * (uint64_t)c->world) {
        snprintf(c->err, sizeof(c->err), "peer blob buffer too small");
        return -1;
    }
    const dsv4_roce_blob_t *all = (const dsv4_roce_blob_t *)blobs;
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        c->peer_addr[p] = all[p].region_addr;
        for (int h = 0; h < c->n_hca; h++) {
            c->peer_rkey[h][p] = all[p].rkey[h];
            if (connect_qp(c, h, p, &all[p]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int drain_cq(dsv4_roce_ctx_t *c, int h) {
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(c->hca[h].cq, 32, wc);
    if (n < 0) {
        set_err(c, "ibv_poll_cq", errno);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        uint32_t peer = (uint32_t)(wc[i].wr_id & 0xffULL);
        uint32_t batch_ops = (uint32_t)(wc[i].wr_id >> 8);
        if (batch_ops == 0) {
            batch_ops = 1;
        }
        if (wc[i].status != IBV_WC_SUCCESS) {
            snprintf(c->err, sizeof(c->err),
                     "RDMA write to rank %u failed: %s (vendor_err 0x%x, seq %u)",
                     (unsigned)peer, ibv_wc_status_str(wc[i].status),
                     wc[i].vendor_err, atomic_load_explicit(&c->last_seq, memory_order_relaxed));
            return -1;
        }
        if (peer < (uint32_t)c->world) {
            c->hca[h].outstanding[peer] -= batch_ops;
            c->hca[h].signaled_outstanding[peer] -= 1;
        }
        atomic_fetch_add_explicit(&c->hca[h].writes_completed, batch_ops, memory_order_relaxed);
        atomic_fetch_add_explicit(&c->writes_completed, batch_ops, memory_order_relaxed);
    }
    return 0;
}

static int drain_all_outstanding(dsv4_roce_ctx_t *c) {
    for (int h = 0; h < c->n_hca; h++) {
        for (;;) {
            if (drain_cq(c, h) != 0) {
                return -1;
            }
            uint32_t rem = 0;
            for (int p = 0; p < c->world; p++) {
                rem += c->hca[h].signaled_outstanding[p];
            }
            if (rem == 0 || !atomic_load_explicit(&c->running, memory_order_relaxed)) {
                break;
            }
            sched_yield();
        }
    }
    return 0;
}

static int wait_sq_room(dsv4_roce_ctx_t *c, int h, int peer, const char *kind) {
    dsv4_roce_hca_t *hca = &c->hca[h];
    // Bound total SQ occupancy strictly below DSV4_ROCE_SEND_DEPTH/4 (64 ops <= 128 WRs < 256).
    // Since unsignaled[peer] < DSV4_ROCE_SIGNAL_INTERVAL (16), >= 49 ops are always covered by
    // in-flight signaled CQEs, guaranteeing forward progress without SQ overflow.
    while (hca->outstanding[peer] >= DSV4_ROCE_SEND_DEPTH / 4) {
        if (drain_cq(c, h) != 0) {
            return -1;
        }
        if (!atomic_load_explicit(&c->running, memory_order_relaxed)) {
            snprintf(c->err, sizeof(c->err),
                     "RoCE proxy stopped with %u %s writes outstanding to rank %d",
                     hca->outstanding[peer], kind, peer);
            return -1;
        }
    }
    return 0;
}

static int post_rdma_write_and_flag(
    dsv4_roce_ctx_t *c, int h, int peer,
    const void *data_ptr, uint32_t data_len, uint64_t remote_data_addr,
    const void *flag_ptr, uint32_t flag_len, uint64_t remote_flag_addr,
    const char *post_label, int *posted_signaled) {
    dsv4_roce_hca_t *hca = &c->hca[h];
    uint32_t batch_ops = hca->unsignaled[peer] + 1;
    int signaled = (batch_ops >= DSV4_ROCE_SIGNAL_INTERVAL);

    struct ibv_sge flag_sge = {
        .addr = (uint64_t)(uintptr_t)flag_ptr,
        .length = flag_len,
        .lkey = 0,
    };
    struct ibv_send_wr flag_wr;
    memset(&flag_wr, 0, sizeof(flag_wr));
    flag_wr.wr_id = signaled ? (((uint64_t)batch_ops << 8) | (uint64_t)peer) : (uint64_t)peer;
    flag_wr.sg_list = &flag_sge;
    flag_wr.num_sge = 1;
    flag_wr.opcode = IBV_WR_RDMA_WRITE;
    flag_wr.send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0);
    flag_wr.wr.rdma.remote_addr = remote_flag_addr;
    flag_wr.wr.rdma.rkey = c->peer_rkey[h][peer];

    struct ibv_send_wr data_wr;
    struct ibv_sge data_sge;
    struct ibv_send_wr *first_wr = &flag_wr;
    if (data_len != 0) {
        data_sge.addr = (uint64_t)(uintptr_t)data_ptr;
        data_sge.length = data_len;
        data_sge.lkey = hca->mr->lkey;
        memset(&data_wr, 0, sizeof(data_wr));
        data_wr.wr_id = (uint64_t)peer;
        data_wr.next = &flag_wr;
        data_wr.sg_list = &data_sge;
        data_wr.num_sge = 1;
        data_wr.opcode = IBV_WR_RDMA_WRITE;
        if (data_len <= hca->max_inline_data) {
            data_wr.send_flags = IBV_SEND_INLINE;
        }
        data_wr.wr.rdma.remote_addr = remote_data_addr;
        data_wr.wr.rdma.rkey = c->peer_rkey[h][peer];
        first_wr = &data_wr;
    }

    struct ibv_send_wr *bad = NULL;
    int rc = ibv_post_send(hca->qp[peer], first_wr, &bad);
    if (rc != 0) {
        set_err(c, post_label, rc);
        return -1;
    }
    hca->outstanding[peer] += 1;
    if (signaled) {
        hca->unsignaled[peer] = 0;
        hca->signaled_outstanding[peer] += 1;
        *posted_signaled = 1;
    } else {
        hca->unsignaled[peer] = batch_ops;
    }
    atomic_fetch_add_explicit(&hca->bytes_posted, data_len, memory_order_relaxed);
    return 0;
}

static int post_op(dsv4_roce_ctx_t *c, uint32_t seq, uint32_t nbytes, int *posted_signaled) {
    if (nbytes == 0 || (nbytes % 16) != 0 || nbytes > c->slot_bytes) {
        snprintf(c->err, sizeof(c->err),
                 "RoCE payload size must be a positive multiple of 16 <= %zu, got %u",
                 c->slot_bytes, nbytes);
        return -1;
    }
    uint32_t slot = seq & DSV4_ROCE_SLOT_MASK;
    const uint8_t *send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
    uint32_t seq_copy = seq;
    uint32_t total_packs = nbytes / 16;

    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        uint32_t pack_offset = 0;
        uint64_t remote = c->peer_addr[p];
        for (int h = 0; h < c->n_hca; h++) {
            if (wait_sq_room(c, h, p, "data") != 0) {
                return -1;
            }
            uint32_t stripe_packs = total_packs / (uint32_t)c->n_hca +
                                    ((uint32_t)h < total_packs % (uint32_t)c->n_hca ? 1u : 0u);
            uint32_t stripe_bytes = stripe_packs * 16;
            uint64_t byte_offset = (uint64_t)pack_offset * 16;
            uint64_t remote_data =
                remote + c->recv_off +
                ((uint64_t)c->rank * DSV4_ROCE_SLOTS + slot) * c->slot_bytes + byte_offset;
            uint64_t remote_flag =
                remote + c->flag_off +
                (((uint64_t)c->rank * DSV4_ROCE_SLOTS + slot) * (uint64_t)c->n_hca +
                 (uint64_t)h) * DSV4_ROCE_FLAG_STRIDE;

            if (post_rdma_write_and_flag(c, h, p, send + byte_offset, stripe_bytes, remote_data,
                                         &seq_copy, 4, remote_flag, "ibv_post_send",
                                         posted_signaled) != 0) {
                return -1;
            }
            pack_offset += stripe_packs;
        }
    }
    atomic_fetch_add_explicit(&c->ops_posted, 1, memory_order_release);
    return 0;
}

static int post_hctrl_op(dsv4_roce_ctx_t *c, uint32_t seq, uint32_t nbytes, int *posted_signaled) {
    uint32_t slot = seq & DSV4_ROCE_HCTRL_SLOT_MASK;
    uint32_t wire_bytes = (nbytes == DSV4_ROCE_HCTRL_FALLBACK_LEN) ? 0u : nbytes;
    if (wire_bytes > DSV4_ROCE_HCTRL_SLOT_BYTES) {
        snprintf(c->err, sizeof(c->err), "hctrl nbytes %u exceeds slot bytes %u",
                 wire_bytes, DSV4_ROCE_HCTRL_SLOT_BYTES);
        return -1;
    }
    const uint8_t *send = c->region + c->hctrl_send_off + (uint64_t)slot * DSV4_ROCE_HCTRL_SLOT_BYTES;
    uint32_t flag_pair[2] = { seq, nbytes };

    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) {
            continue;
        }
        if (wait_sq_room(c, 0, p, "hctrl") != 0) {
            return -1;
        }
        uint64_t remote = c->peer_addr[p];
        uint64_t remote_data =
            remote + c->hctrl_recv_off + (uint64_t)slot * DSV4_ROCE_HCTRL_SLOT_BYTES;
        uint64_t remote_flag =
            remote + c->hctrl_flag_off + (uint64_t)slot * DSV4_ROCE_FLAG_STRIDE;

        if (post_rdma_write_and_flag(c, 0, p, send, wire_bytes, remote_data,
                                     flag_pair, sizeof(flag_pair), remote_flag,
                                     "ibv_post_send(hctrl)", posted_signaled) != 0) {
            return -1;
        }
    }
    atomic_fetch_add_explicit(&c->ops_posted, 1, memory_order_release);
    return 0;
}

static int drain_all_hcas(dsv4_roce_ctx_t *c) {
    for (int h = 0; h < c->n_hca; h++) {
        if (drain_cq(c, h) != 0) {
            return -1;
        }
    }
    return 0;
}

// Returns 1 if the thread parked and woke up, 0 if no park was requested, -1 on error.
static int maybe_park_quiescent(dsv4_roce_ctx_t *c) {
    if (atomic_load_explicit(&c->park_state, memory_order_acquire) != DSV4_PARK_REQUESTED) {
        return 0;
    }
    if (drain_all_outstanding(c) != 0) {
        return -1;
    }
    uint32_t expected = DSV4_PARK_REQUESTED;
    if (!atomic_compare_exchange_strong_explicit(
            &c->park_state, &expected, DSV4_PARK_SLEEPING,
            memory_order_acq_rel, memory_order_acquire)) {
        return 0;
    }
    while (atomic_load_explicit(&c->park_state, memory_order_acquire) == DSV4_PARK_SLEEPING &&
           atomic_load_explicit(&c->running, memory_order_relaxed)) {
        futex_wait(&c->park_state, DSV4_PARK_SLEEPING);
    }
    return 1;
}

// Returns 1 if work was processed, 0 if doorbell was idle, -1 on error.
static int poll_hctrl_doorbell(dsv4_roce_ctx_t *c, volatile uint32_t *hdb) {
    uint32_t hseq = __atomic_load_n(&hdb[0], __ATOMIC_RELAXED);
    uint32_t hlast = atomic_load_explicit(&c->last_hctrl_seq, memory_order_relaxed);
    if (hseq == hlast) {
        return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t hpending = hseq - hlast;
    if (hpending > DSV4_ROCE_HCTRL_SLOTS) {
        snprintf(c->err, sizeof(c->err),
                 "hctrl doorbell skipped %u ops (last %u, now %u)", hpending, hlast, hseq);
        return -1;
    }
    int posted_signaled = 0;
    uint32_t s = hlast;
    for (; hpending > 0; hpending--) {
        s = (s + 1 == 0) ? 1u : (s + 1);
        uint32_t nbytes = __atomic_load_n(&hdb[8 + (s & DSV4_ROCE_HCTRL_SLOT_MASK)], __ATOMIC_RELAXED);
        if (post_hctrl_op(c, s, nbytes, &posted_signaled) != 0) {
            return -1;
        }
        atomic_store_explicit(&c->last_hctrl_seq, s, memory_order_release);
    }
    if (posted_signaled && drain_cq(c, 0) != 0) {
        return -1;
    }
    return 1;
}

static int poll_data_doorbell(dsv4_roce_ctx_t *c, volatile uint32_t *ctrl) {
    uint32_t seq = __atomic_load_n(&ctrl[0], __ATOMIC_RELAXED);
    uint32_t cur_last = atomic_load_explicit(&c->last_seq, memory_order_relaxed);
    if (seq == cur_last) {
        return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t pending = seq - cur_last;
    if (pending > DSV4_ROCE_SLOTS) {
        snprintf(c->err, sizeof(c->err),
                 "doorbell skipped %u ops (last %u, now %u)", pending, cur_last, seq);
        return -1;
    }
    int posted_signaled = 0;
    for (uint32_t s = cur_last + 1; pending > 0; s++, pending--) {
        uint32_t nbytes = __atomic_load_n(&ctrl[8 + (s & DSV4_ROCE_SLOT_MASK)], __ATOMIC_RELAXED);
        if (post_op(c, s, nbytes, &posted_signaled) != 0) {
            return -1;
        }
        atomic_store_explicit(&c->last_seq, s, memory_order_release);
    }
    if (posted_signaled && drain_all_hcas(c) != 0) {
        return -1;
    }
    return 1;
}

static void *proxy_main(void *arg) {
    dsv4_roce_ctx_t *c = (dsv4_roce_ctx_t *)arg;
    if (c->pinned_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((size_t)c->pinned_cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
    volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
    volatile uint32_t *hdb = (volatile uint32_t *)(c->region + c->hctrl_db_off);
    uint64_t idle = 0;
    const struct timespec nap = {0, 20000};

    while (atomic_load_explicit(&c->running, memory_order_relaxed)) {
        int hrc = poll_hctrl_doorbell(c, hdb);
        if (hrc < 0) {
            atomic_store(&c->failed, 1);
            return NULL;
        }
        if (hrc > 0) {
            idle = 0;
            continue;
        }

        int drc = poll_data_doorbell(c, ctrl);
        if (drc < 0) {
            atomic_store(&c->failed, 1);
            return NULL;
        }
        if (drc > 0) {
            idle = 0;
            continue;
        }

        idle++;
        if ((idle & 63ULL) == 0) {
            // Check quiescent futex park every 64 spins so hot ctrl[0] polling avoids ldar.
            int prc = maybe_park_quiescent(c);
            if (prc < 0) {
                atomic_store(&c->failed, 1);
                return NULL;
            }
            if (prc > 0) {
                idle = 0;
                continue;
            }
            if (drain_all_hcas(c) != 0) {
                atomic_store(&c->failed, 1);
                return NULL;
            }
        }
        if (idle >= DSV4_ROCE_IDLE_SPINS) {
            nanosleep(&nap, NULL);
        }
    }
    return NULL;
}

int dsv4_roce_start(dsv4_roce_ctx_t *c) {
    if (atomic_load(&c->running)) {
        return 0;
    }
    if (!c->started) {
        volatile uint32_t *ctrl = (volatile uint32_t *)(c->region + c->ctrl_off);
        atomic_store_explicit(&c->last_seq, ctrl[0], memory_order_relaxed);
        c->started = 1;
    }
    atomic_store(&c->park_state, DSV4_PARK_ACTIVE);
    atomic_store(&c->failed, 0);
    atomic_store(&c->running, 1);
    int rc = pthread_create(&c->thread, NULL, proxy_main, c);
    if (rc != 0) {
        atomic_store(&c->running, 0);
        set_err(c, "pthread_create", rc);
        return -1;
    }
    return 0;
}

void dsv4_roce_park_quiescent(dsv4_roce_ctx_t *c) {
    if (c == NULL || !atomic_load_explicit(&c->running, memory_order_acquire)) {
        return;
    }
    uint32_t expected = DSV4_PARK_ACTIVE;
    atomic_compare_exchange_strong_explicit(
        &c->park_state, &expected, DSV4_PARK_REQUESTED,
        memory_order_acq_rel, memory_order_acquire);
}

void dsv4_roce_wake_quiescent(dsv4_roce_ctx_t *c) {
    if (c == NULL) {
        return;
    }
    uint32_t prev = atomic_exchange_explicit(&c->park_state, DSV4_PARK_ACTIVE, memory_order_acq_rel);
    if (prev == DSV4_PARK_SLEEPING) {
        futex_wake_all(&c->park_state);
    }
}

int dsv4_roce_is_parked(dsv4_roce_ctx_t *c) {
    if (c == NULL) {
        return 0;
    }
    return atomic_load_explicit(&c->park_state, memory_order_acquire) == DSV4_PARK_SLEEPING ? 1 : 0;
}

void dsv4_roce_stop(dsv4_roce_ctx_t *c) {
    if (atomic_exchange(&c->running, 0)) {
        dsv4_roce_wake_quiescent(c);
        pthread_join(c->thread, NULL);
    }
}

int dsv4_roce_failed(dsv4_roce_ctx_t *c) { return atomic_load(&c->failed); }

const char *dsv4_roce_error(dsv4_roce_ctx_t *c) { return c->err; }

uint64_t dsv4_roce_stat(dsv4_roce_ctx_t *c, int which) {
    switch (which) {
    case 0:
        return atomic_load_explicit(&c->ops_posted, memory_order_acquire);
    case 1:
        return atomic_load_explicit(&c->writes_completed, memory_order_acquire);
    case 2:
        return (uint64_t)atomic_load_explicit(&c->last_seq, memory_order_acquire);
    default:
        return 0;
    }
}

uint64_t dsv4_roce_hca_stat(dsv4_roce_ctx_t *c, int hca, int which) {
    if (hca < 0 || hca >= c->n_hca) {
        return 0;
    }
    switch (which) {
    case 0:
        return atomic_load_explicit(&c->hca[hca].writes_completed, memory_order_acquire);
    case 1:
        return atomic_load_explicit(&c->hca[hca].bytes_posted, memory_order_acquire);
    default:
        return 0;
    }
}

int dsv4_roce_hctrl_send(dsv4_roce_ctx_t *c, const void *data, uint32_t len, uint32_t seq) {
    if (c == NULL || seq == 0 || atomic_load_explicit(&c->failed, memory_order_acquire)) {
        return -1;
    }
    if (len != DSV4_ROCE_HCTRL_FALLBACK_LEN && len > DSV4_ROCE_HCTRL_SLOT_BYTES) {
        snprintf(c->err, sizeof(c->err), "hctrl send len %u exceeds %u", len, DSV4_ROCE_HCTRL_SLOT_BYTES);
        return -1;
    }
    dsv4_roce_wake_quiescent(c);
    uint32_t slot = seq & DSV4_ROCE_HCTRL_SLOT_MASK;
    if (len > 0 && len != DSV4_ROCE_HCTRL_FALLBACK_LEN) {
        if (data == NULL) {
            return -1;
        }
        memcpy(c->region + c->hctrl_send_off + (uint64_t)slot * DSV4_ROCE_HCTRL_SLOT_BYTES, data, len);
    }
    volatile uint32_t *hdb = (volatile uint32_t *)(c->region + c->hctrl_db_off);
    __atomic_store_n(&hdb[8 + slot], len, __ATOMIC_RELAXED);
    __atomic_store_n(&hdb[0], seq, __ATOMIC_RELEASE);
    return 0;
}

int dsv4_roce_hctrl_try_recv(dsv4_roce_ctx_t *c, uint32_t expected_seq, void *out_buf, uint32_t out_cap,
                            uint32_t *out_len) {
    if (c == NULL || expected_seq == 0 || out_len == NULL) {
        return -1;
    }
    uint32_t slot = expected_seq & DSV4_ROCE_HCTRL_SLOT_MASK;
    volatile uint32_t *fl =
        (volatile uint32_t *)(c->region + c->hctrl_flag_off + (uint64_t)slot * DSV4_ROCE_FLAG_STRIDE);
    uint32_t got = __atomic_load_n(&fl[0], __ATOMIC_RELAXED);
    if (got != expected_seq) {
        if (atomic_load_explicit(&c->failed, memory_order_relaxed)) {
            return -1;
        }
        return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t len = __atomic_load_n(&fl[1], __ATOMIC_RELAXED);
    *out_len = len;
    if (len != DSV4_ROCE_HCTRL_FALLBACK_LEN) {
        if (len > out_cap || (len > 0 && out_buf == NULL)) {
            snprintf(c->err, sizeof(c->err), "hctrl recv len %u exceeds cap %u", len, out_cap);
            return -1;
        }
        if (len > 0) {
            memcpy(out_buf, c->region + c->hctrl_recv_off + (uint64_t)slot * DSV4_ROCE_HCTRL_SLOT_BYTES, len);
        }
    }
    return 1;
}

void dsv4_roce_destroy(dsv4_roce_ctx_t *c) {
    if (c == NULL) {
        return;
    }
    dsv4_roce_stop(c);
    for (int h = 0; h < DSV4_ROCE_MAX_HCAS; h++) {
        dsv4_roce_hca_t *hca = &c->hca[h];
        for (int p = 0; p < DSV4_ROCE_MAX_PEERS; p++) {
            if (hca->qp[p] != NULL) {
                ibv_destroy_qp(hca->qp[p]);
            }
        }
        if (hca->cq != NULL) {
            ibv_destroy_cq(hca->cq);
        }
        if (hca->mr != NULL) {
            ibv_dereg_mr(hca->mr);
        }
        if (hca->pd != NULL) {
            ibv_dealloc_pd(hca->pd);
        }
        if (hca->ctx != NULL) {
            ibv_close_device(hca->ctx);
        }
    }
    free(c);
}
