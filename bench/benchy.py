# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""llama-benchy parts: decode speed and TTFT by context depth (the headline is depth 0), and concurrent streams.

Every request is a 2048-token prompt and exactly 128 generated tokens (tg128@pp2048), sent after `depth` tokens of
context. TTFT is llama-benchy's e2e_ttft: request sent to first content token, single stream. A point counts only
when llama-benchy exits 0 and every one of its requests streamed all 128 tokens without an error.
"""

import hashlib
import json
import os
import statistics
import subprocess

from . import files
from .stats import finite, summary

PROMPT_TOKENS = 2048
GEN_TOKENS = 128
CHAT_MARGIN = 64  # chat-template tokens around the prompt, for the context-fit check
TIMEOUT_S = 3 * 3600
MIN_DECODE_WINDOW_S = 1.0
# llama-benchy 0.4.0 builds its prompts from this book, cached under $HOME/.cache/llama-benchy/<md5 of the URL>.txt
# as the text from the Gutenberg header on. It runs with HOME inside the repo's cache, where that file is written
# and checked here, so every host tokenizes the same corpus.
BOOK_URL = "https://www.gutenberg.org/files/1661/1661-0.txt"
BOOK_TEXT_SHA256 = "8a2f79a2f4601cfe6e25830c29c1a25c7a3d906285a989948117568f8077ab2c"
BOOK_START = "*** START OF THE PROJECT GUTENBERG EBOOK"


def headline(run, runs=3):
    return depth(run, [0], runs, name="headline")


def depth(run, depths=(0, 4096, 16384, 32768), runs=3, name="depth"):
    """{decode_tps, ttft_ms} keyed by depth, single stream."""
    fit = [d for d in depths if d + PROMPT_TOKENS + GEN_TOKENS + CHAT_MARGIN <= (run.max_len or 0)]
    if len(fit) < len(depths):
        run.errors.append(f"{name}: depths {sorted(set(depths) - set(fit))} do not fit {run.max_len} tokens")
    rows, _ = _benchy(run, name, fit, [1], runs) if fit else ([], {})
    out = {"decode_tps": {}, "ttft_ms": {}}
    for b in rows:
        out["decode_tps"][str(b["context_size"])] = _values(b.get("tg_req_throughput"))
        out["ttft_ms"][str(b["context_size"])] = _values(b.get("e2e_ttft"))
    return out


def conc(run, levels=(1, 2, 4, 8), runs=2):
    """Per number of streams at depth 0: llama-benchy's total and per-stream rates, and decode_tps, the rate while
    every stream decodes (the total also counts the wait for the other streams' prefills)."""
    rows, requests = _benchy(run, "conc", [0], list(levels), runs)
    windows = decode_windows(requests)
    return {str(b["concurrency"]): {"agg_tps": _values(b.get("tg_throughput")),
                                    "per_stream_tps": _run_means(b.get("tg_req_throughput"), b["concurrency"], runs),
                                    "decode_tps": summary(windows.get(b["concurrency"], []))} for b in rows}


def _benchy(run, name, depths, levels, runs):
    """llama-benchy's measured rows of the points whose requests all completed, and its requests (read_progress)."""
    check_tokenizer(run)
    home = os.path.join(run.cache, "llama-benchy-home")
    run.inputs["llama_benchy_book_sha256"] = hashlib.sha256(book_text(home)).hexdigest()
    result, progress = run.path(f"benchy_{name}.json"), run.path(f"benchy_{name}.progress.jsonl")
    cmd = [run.tool("llama-benchy"), "--base-url", run.url, "--model", run.model, "--tokenizer", run.tokenizer,
           "--book-url", BOOK_URL, "--pp", str(PROMPT_TOKENS), "--tg", str(GEN_TOKENS),
           "--depth", *map(str, depths), "--concurrency", *map(str, levels), "--runs", str(runs),
           "--latency-mode", "generation", "--no-cache", "--exact-tg", "--skip-coherence", "--format", "json",
           "--save-result", result, "--emit-progress", progress, *extra_body_args(run.body)]
    rc = run.exec(cmd, f"benchy_{name}.log", TIMEOUT_S, env=dict(os.environ, HOME=home))
    try:
        with open(result) as f:
            rows = [b for b in json.load(f)["benchmarks"] if not b.get("is_context_prefill_phase")]
    except (OSError, ValueError, KeyError):
        rows = []
    if rc != 0 or not rows:
        run.errors.append(f"{name}: llama-benchy exited {rc}" + ("" if rows else " without a result"))
        return [], {}
    requests = read_progress(progress)
    bad = incomplete_points(requests, {(d, c) for d in depths for c in levels}, runs)
    for point, why in sorted(bad.items()):
        run.errors.append(f"{name}: depth {point[0]}, concurrency {point[1]}: {why}; not measured")
    return [b for b in rows if (b["context_size"], b["concurrency"]) not in bad], requests


def check_tokenizer(run):
    """Load the tokenizer offline before timing: llama-benchy falls back to GPT-2 when it cannot, which would send
    prompts of another length as 2048 tokens."""
    code = "import sys; from transformers import AutoTokenizer; AutoTokenizer.from_pretrained(sys.argv[1])"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        subprocess.run([run.tool("python"), "-c", code, run.tokenizer], env=env, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"cannot load the tokenizer at {run.tokenizer} ({e}); pass --tokenizer") from None


def book_text(home):
    name = hashlib.md5(BOOK_URL.encode()).hexdigest() + ".txt"
    path = os.path.join(home, ".cache", "llama-benchy", name)
    return files.pinned(path, BOOK_URL, BOOK_TEXT_SHA256, transform=_book_body)


def _book_body(raw):
    text = raw.decode("utf-8")
    start = text.find(BOOK_START)
    return (text[start:] if start != -1 else text).encode()


def extra_body_args(body):
    """llama-benchy --extra-body key=value pairs (JSON values). It splits on commas, so no value may hold one."""
    out = []
    for k, v in body.items():
        val = v if isinstance(v, str) else json.dumps(v)
        if "," in val:
            raise ValueError(f"llama-benchy would split the --extra-body value of {k}: {val}")
        out += ["--extra-body", f"{k}={val}"]
    return out


def _values(metric):
    vals = metric.get("values") if isinstance(metric, dict) else None
    return summary(vals) if isinstance(vals, list) else None


def _run_means(metric, concurrency, runs):
    vals = metric.get("values") if isinstance(metric, dict) else None
    if (not isinstance(vals, list)
            or isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0
            or isinstance(runs, bool) or not isinstance(runs, int) or runs <= 0
            or len(vals) != runs * concurrency):
        return None
    means = []
    for i in range(runs):
        chunk = vals[i * concurrency:(i + 1) * concurrency]
        if all(finite(x) for x in chunk):
            means.append(statistics.fmean(chunk))
    return summary(means)


def read_progress(path):
    """llama-benchy's progress events, read once, as {request id: {key: (context_size, concurrency, run_index),
    first, end, error, total, chunks: [(ts, tokens, estimated)]}}."""
    reqs = {}
    try:
        with open(path) as f:
            for line in f:
                try:
                    _fold(reqs, json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return reqs


def _fold(reqs, e):
    t, rid, ts = e.get("type"), e.get("request_id"), e.get("ts")
    if t == "request_start":
        reqs[rid] = {"key": (e.get("context_size"), e.get("concurrency"), e.get("run_index")), "chunks": []}
    elif rid not in reqs:
        return
    elif t == "request_end":
        reqs[rid].update(end=ts, error=e.get("error") or None, total=e.get("total_tokens"))
    elif t == "request_first_token" and finite(ts):
        reqs[rid].setdefault("first", ts)
    elif t == "tokens" and finite(ts) and finite(e.get("count")):
        reqs[rid]["chunks"].append((ts, e["count"], bool(e.get("estimated"))))


def incomplete_points(reqs, points, runs):
    """{(context_size, concurrency): why} for each requested point with fewer than runs x concurrency requests, or
    whose requests did not all end without an error and with GEN_TOKENS tokens (llama-benchy ignores error messages
    inside a stream, so a short stream can look like a success)."""
    by_point = {}
    for r in reqs.values():
        by_point.setdefault(r["key"][:2], []).append(r)
    bad = {}
    for d, c in points:
        rr = by_point.get((d, c), [])
        if len(rr) != runs * c:
            bad[(d, c)] = f"{len(rr)} of {runs * c} requests"
        elif any(r.get("error") for r in rr):
            bad[(d, c)] = "failed requests"
        elif any(r.get("total") != GEN_TOKENS for r in rr):
            bad[(d, c)] = f"requests with other than {GEN_TOKENS} tokens"
    return bad


def decode_windows(reqs, min_window=MIN_DECODE_WINDOW_S):
    """{concurrency: [tok/s per run]} at depth 0, while every stream decodes: from the last stream's first token to
    the first stream's last token, counting the token ids streamed inside that window. Runs that decode together
    for less than min_window seconds, or whose window holds estimated counts, are left out."""
    runs = {}
    for r in reqs.values():
        if r["key"][0] == 0:
            runs.setdefault(r["key"][1:], []).append(r)
    out = {}
    for (c, _), rr in runs.items():
        if len(rr) != c or any(r.get("error") or "first" not in r or not r["chunks"] for r in rr):
            continue
        lo, hi = max(r["first"] for r in rr), min(r["chunks"][-1][0] for r in rr)
        inside = [(n, est) for r in rr for ts, n, est in r["chunks"] if lo < ts <= hi]
        if hi - lo >= min_window and inside and not any(est for _, est in inside):
            out.setdefault(c, []).append(sum(n for n, _ in inside) / (hi - lo))
    return out
