# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""SemiAnalysis InferenceX AgentX through NVIDIA aiperf: recorded coding-agent sessions replayed with their timing
and subagent fan-out, one 30-minute run per number of concurrent agents.

The traces drop every request over 256,000 tokens, so the server must serve at least that much context. aiperf
locks the scenario and marks a run that breaks it invalid. Each run's exports stay in agentx_c<N>/.
"""

import json
import os
import urllib.parse

from . import api, files, run as runlib

AIPERF_VERSION = "0.13.0"
DATASET = "semianalysis_cc_traces_weka_062126_256k"
DATASET_REPO = "semianalysisai/cc-traces-weka-062126-256k"  # what aiperf 0.13.0 loads for DATASET
DATASET_SHA = "8fecd2fc56694469f758f0afbbb6335ad3043740"
TRACES_SHA256 = "e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef"
TRACES_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_SHA}/traces.jsonl"
HF_CACHE_ENV_OVERRIDES = ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "HF_ASSETS_CACHE")
MIN_CONTEXT = 256000
TIMEOUT_S = 2 * 3600
ARGS = ["--scenario", "inferencex-agentx-mvp", "--public-dataset", DATASET, "--endpoint-type", "chat",
        "--streaming", "--use-server-token-count", "--cache-bust", "first_turn_prefix",
        "--system-idle-gap-cap-seconds", "10", "--benchmark-duration", "1800", "--random-seed", "20260707",
        "--ui", "none"]
STATS = ("avg", "p10", "p50", "p90", "p99")
DISTRIBUTIONS = {"output_tps": "output_token_throughput", "per_user_tps": "output_token_throughput_per_user",
                 "ttft_ms": "time_to_first_token", "request_latency_ms": "request_latency"}
TOTALS = {"requests": "request_count", "errors": "error_request_count",
          "context_overflow": "context_overflow_count", "cache_read_pct": "overall_usage_prompt_cache_read_pct"}


def agentx(run, agents=(1, 2, 4)):
    if (run.max_len or 0) < MIN_CONTEXT:
        run.errors.append(f"agentx: the server serves {run.max_len} tokens of context, the traces need {MIN_CONTEXT}")
        return None
    check_dataset()
    traces_file(run.cache)
    run.inputs["agentx_dataset"] = f"{DATASET_REPO}@{DATASET_SHA}"
    run.inputs["agentx_traces_sha256"] = TRACES_SHA256
    out = {str(n): point(run, n) for n in agents}
    check_dataset()
    return out


def check_dataset():
    """aiperf loads the traces from the dataset's main branch; stop unless that is still the pinned commit."""
    info = json.loads(api.get_text(f"https://huggingface.co/api/datasets/{DATASET_REPO}", timeout=60))
    if info.get("sha") != DATASET_SHA:
        raise SystemExit(f"{DATASET_REPO} is at {info.get('sha')}, not the pinned {DATASET_SHA}")
    return DATASET_SHA


def traces_file(cache_dir):
    """Download once and verify traces.jsonl at the pinned revision by SHA-256 on every run."""
    path = os.path.join(cache_dir, f"agentx-traces-{TRACES_SHA256[:12]}.jsonl")
    return files.pinned_path(path, TRACES_URL, TRACES_SHA256)


def hf_home_dir(run):
    """Isolated HF_HOME inside run.cache so aiperf cannot silently reuse an unverified Hugging Face cache."""
    return os.path.join(run.cache, "hf-agentx", DATASET_SHA)


def verify_hf_cache(hf_home):
    """Check any Hub repo cache written under hf_home against DATASET_SHA and TRACES_SHA256."""
    repo_dir = os.path.join(hf_home, "hub", "datasets--" + DATASET_REPO.replace("/", "--"))
    if not os.path.isdir(repo_dir):
        return []
    issues = []
    refs_main = os.path.join(repo_dir, "refs", "main")
    if os.path.lexists(refs_main):
        try:
            with open(refs_main) as f:
                ref = f.read().strip()
        except OSError as e:
            issues.append(f"cannot read HF cache refs/main ({e})")
        else:
            if ref != DATASET_SHA:
                issues.append(f"HF cache refs/main is {ref}, not the pinned {DATASET_SHA}")
    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if os.path.isdir(snapshots_dir):
        for root, dirnames, filenames in os.walk(snapshots_dir):
            dirnames.sort()
            for name in sorted(filenames):
                if name != "traces.jsonl":
                    continue
                trace_path = os.path.join(root, name)
                rel = os.path.relpath(trace_path, hf_home)
                try:
                    digest = files.sha256_file(trace_path)
                except OSError as e:
                    issues.append(f"cannot read HF cache {rel} ({e})")
                else:
                    if digest != TRACES_SHA256:
                        issues.append(f"HF cache {rel} sha256 is {digest}, not {TRACES_SHA256}")
    return issues


def point(run, n):
    art = run.path(f"agentx_c{n}")
    extra = json.dumps(dict(run.body, ignore_eos=True))
    cmd = [run.tool("aiperf"), "profile", "--url", run.url, "--model", run.model,
           "--tokenizer", run.tokenizer, *ARGS, "--extra-inputs", extra, "--concurrency", str(n),
           "--output-artifact-dir", art]
    hf_home = hf_home_dir(run)
    os.makedirs(hf_home, exist_ok=True)
    before = run.counters()
    rc = run.exec(cmd, f"agentx_c{n}.log", TIMEOUT_S, env=agentx_env(run))
    run.errors.extend(f"agentx {n}: {msg}" for msg in verify_hf_cache(hf_home))
    try:
        with open(os.path.join(art, "profile_export_aiperf.json")) as f:
            out = metrics(json.load(f))
    except (OSError, ValueError) as e:
        run.errors.append(f"agentx {n}: aiperf exited {rc} without a readable export ({e})")
        return None
    out["engine"] = runlib.engine_stats(before, run.counters())
    run.errors.extend(f"agentx {n}: {msg}" for msg in problems(out, rc))
    return out


def agentx_env(run):
    """Subprocess environment for aiperf with NO_PROXY for the server and an isolated HF_HOME."""
    return engine_bypasses_proxy(run.url, hf_home=hf_home_dir(run))


def engine_bypasses_proxy(url, hf_home=None):
    """The environment with the server's host in NO_PROXY: the traces may come through a proxy, the server not."""
    host = urllib.parse.urlsplit(url).hostname
    no_proxy = ",".join(x for x in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy"), host) if x)
    env = dict(os.environ, NO_PROXY=no_proxy, no_proxy=no_proxy)
    if hf_home is not None:
        env["HF_HOME"] = hf_home
        for key in HF_CACHE_ENV_OVERRIDES:
            env.pop(key, None)
    return env


def metrics(doc):
    """One point from aiperf's profile_export_aiperf.json."""
    def stats(tag):
        m = doc.get(tag) or {}
        return {k: m[k] for k in STATS if k in m} or None
    meta = doc.get("metadata") or {}
    out = {k: stats(tag) for k, tag in DISTRIBUTIONS.items()}
    out.update({k: (stats(tag) or {}).get("avg") for k, tag in TOTALS.items()})
    out.update(valid=meta.get("submission_valid"), invalid_reasons=meta.get("submission_invalid_reasons") or [],
               complete=doc.get("is_complete"), aiperf_version=doc.get("aiperf_version"))
    return out


def problems(p, rc):
    checks = ((rc, f"aiperf exited {rc}"),
              (p["aiperf_version"] != AIPERF_VERSION, f"aiperf {p['aiperf_version']}, not {AIPERF_VERSION}"),
              (p["complete"] is not True, "the run is incomplete"),
              (p["errors"], f"{p['errors']} failed requests"),
              (p["valid"] is not True, "not a valid run: " + (", ".join(p["invalid_reasons"]) or "no reason given")),
              (not p["output_tps"], "no output throughput"),
              (not (p["cache_read_pct"] or p["engine"]["prefix_cache_hits"]),
               "no prefix-cache hits (the traces need prefix caching)"))
    return [msg for failed, msg in checks if failed]
