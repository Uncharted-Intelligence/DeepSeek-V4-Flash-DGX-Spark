# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Purrformance: one fixed prompt, sent byte for byte, one cold request at a time.

Thinking off, temperature 0, seed 1234, no max_tokens. 3 warm-ups, then 20 measured runs, each cut 60 s after it
was sent. Every request has its own cache_salt, so none reuses another's cached prefix, and any prefix-cache hit
is an error. Each request waits for an idle server first. Every metric comes from the same streamed requests.
"""

import hashlib
import os
import time

from . import api, run as runlib
from .stats import percentile, summary

PROMPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "purrformance.txt")
PROMPT_SHA256 = "f25e21f776d2bfa2902daa1cac9485a59ad64753fe72055405b8c2bb34a31d37"
WARMUPS, RUNS = 3, 20
TIME_LIMIT_S = 60.0
SEED = 1234
IDLE_WAIT_S = 30
BUSY = ("vllm:num_requests_running", "vllm:num_requests_waiting")
METRICS = ("ttft_ms", "decode_tps", "tpot_ms", "e2e_tps", "total_s", "prefill_tps", "output_tokens")


def purrformance(run):
    prompt = load_prompt()
    rows, before = [], None
    for i in range(WARMUPS + RUNS):
        if not wait_idle(run):
            run.errors.append(f"purrformance: the server was not idle within {IDLE_WAIT_S} s, "
                              f"stopped before request {i + 1}")
            break
        if i == WARMUPS:
            before = run.counters()
        row = analyze(api.stream_chat(run.url, request_body(run, prompt, i), TIME_LIMIT_S))
        if "error" in row:
            run.errors.append(f"purrformance request {i + 1}: {row['error']}")
        rows.append(dict(row, warmup=i < WARMUPS))
    run.save("purrformance_requests.json", rows)
    out = summarize([r for r in rows if not r["warmup"]])
    out["engine"] = runlib.engine_stats(before, run.counters()) if before is not None else None
    hits = (out["engine"] or {}).get("prefix_cache_hits")
    if hits is None:
        run.errors.append("purrformance: no prefix-cache counters, so the runs are not shown to be cold")
    elif hits:
        run.errors.append(f"purrformance: {hits:.0f} prefix-cache hits, so the runs were not cold")
    return out


def load_prompt():
    with open(PROMPT, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != PROMPT_SHA256:
        raise SystemExit(f"{PROMPT} is not the Purrformance prompt")
    return raw.decode()


def request_body(run, prompt, i):
    """No max_tokens; a salt of its own, so the request is cold."""
    return run.chat_body(prompt, seed=SEED, cache_salt=f"{run.salt}-purr-{i}")


def wait_idle(run):
    """True once one scrape shows both busy gauges at 0; False after IDLE_WAIT_S."""
    deadline = time.monotonic() + IDLE_WAIT_S
    while True:
        m = run.counters()
        if all(m.get(g) == 0 for g in BUSY):
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.5)


def analyze(reply):
    """One request's metrics. A cut request's end-to-end time is the cutoff, with the tokens its last usage covered."""
    row = reply.timing()
    if "error" in row:
        return row
    k, decode_s = row.pop("decode_tokens"), row.pop("decode_s")
    row.update(e2e_tps=row["output_tokens"] / row["total_s"],
               gaps_ms=[(b[0] - a[0]) * 1000 for a, b in zip(reply.events, reply.events[1:])],
               output_sha256=hashlib.sha256(reply.text.encode()).hexdigest()[:16])
    if k > 0 and decode_s > 0:
        row.update(decode_tps=k / decode_s, tpot_ms=decode_s * 1000 / k)
    if row["prompt_tokens"]:
        row["prefill_tps"] = row["prompt_tokens"] / (row["ttft_ms"] / 1000)
    return row


def summarize(rows):
    """Each metric's summary over the measured runs, chunk-gap percentiles over all gaps, and how the runs ended."""
    ok = [r for r in rows if "error" not in r]
    out = {k: summary([r.get(k) for r in ok]) for k in METRICS}
    gaps = [g for r in ok for g in r["gaps_ms"]]
    out["chunk_gap_ms"] = {f"p{q}": round(percentile(gaps, q), 3) if gaps else None for q in (50, 99)}
    out.update(runs=len(rows), ok=len(ok), hit_limit=sum(r.get("finish") == "time_limit" for r in ok),
               distinct_outputs=len({r["output_sha256"] for r in ok}))
    return out
