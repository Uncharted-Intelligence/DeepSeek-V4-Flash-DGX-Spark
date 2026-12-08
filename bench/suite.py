# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Content suite: single-stream decode speed and TTFT across fixed prompt categories.

Six categories take the first questions of Spec-Bench (downloaded at a pinned commit and checked, not vendored);
mtp9 is the nine prompts of am17an's MTP benchmark (downloaded the same way). Every request asks for at most 512 tokens, one at a time. A category's decode rate
is the tokens streamed after each request's first content chunk over the time from that chunk to the last, summed
over its requests; suite_mean is the plain mean over categories.
"""

import ast
import json
import os

from . import api, files, run as runlib
from .stats import summary

SPEC_BENCH_URL = ("https://raw.githubusercontent.com/hemingkx/Spec-Bench/"
                  "fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl")
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
MTP9_URL = ("https://gist.githubusercontent.com/am17an/228edfb84ed082aa88e3865d6fa27090/raw/"
            "887b8ce263bbe74d2f43e04d94d6b7871a7a20a0/mtp-bench.py")
MTP9_SHA256 = "a48607576a854d79f68f4f66e504c8104930b56e6f2338bd85a7e33910fec6e6"
OUTPUT_TOKENS = 512
PER_CATEGORY = 10
# Spec-Bench categories behind each entry; the entry's prompts are split evenly over them, first ones first.
SOURCES = {"code": ["coding"], "math": ["math", "math_reasoning"], "prose": ["writing", "roleplay", "humanities"],
           "extraction": ["extraction"], "summarize": ["summarization"], "rag": ["rag"]}


def suite(run):
    questions = spec_bench(run.cache)
    run.inputs.update(spec_bench_sha256=SPEC_BENCH_SHA256, mtp9_sha256=MTP9_SHA256)
    prompts = {name: pick(questions, cats, PER_CATEGORY) for name, cats in SOURCES.items()}
    prompts["mtp9"] = mtp9(run.cache)
    before = run.counters()
    out = {name: category(run, name, ps) for name, ps in prompts.items()}
    rates = [c["decode_tps"] for c in out.values() if c["decode_tps"]]
    out["suite_mean"] = round(sum(rates) / len(rates), 3) if len(rates) == len(prompts) else None
    out["engine"] = runlib.engine_stats(before, run.counters())
    return out


def spec_bench(cache_dir):
    """Spec-Bench's questions, downloaded once into cache_dir and checked against the pinned sha256 on every run."""
    path = os.path.join(cache_dir, f"spec_bench-{SPEC_BENCH_SHA256[:12]}.jsonl")
    raw = files.pinned(path, SPEC_BENCH_URL, SPEC_BENCH_SHA256)
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def mtp9(cache_dir):
    """The PROMPTS list of am17an's mtp-bench.py, read as a literal (the script is never run)."""
    raw = files.pinned(os.path.join(cache_dir, f"mtp-bench-{MTP9_SHA256[:12]}.py"), MTP9_URL, MTP9_SHA256)
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["PROMPTS"]:
            return [p["prompt"] for p in ast.literal_eval(node.value)]
    raise SystemExit(f"{MTP9_URL} has no PROMPTS list")


def pick(questions, categories, n):
    """The first turn of the first questions of each category, n in all, split evenly (earlier categories first)."""
    base, extra = divmod(n, len(categories))
    out = []
    for i, cat in enumerate(categories):
        want = base + (i < extra)
        got = [q["turns"][0] for q in questions if q.get("category") == cat][:want]
        if len(got) < want:
            raise SystemExit(f"Spec-Bench has {len(got)} {cat} questions, need {want}")
        out += got
    return out


def category(run, name, prompts):
    rows = []
    for i, prompt in enumerate(prompts):
        body = run.chat_body(prompt, max_completion_tokens=OUTPUT_TOKENS, seed=0)
        rows.append(api.stream_chat(run.url, body).timing())
        if "error" in rows[-1]:
            run.errors.append(f"suite {name} prompt {i + 1}: {rows[-1]['error']}")
    run.save(f"suite_{name}.json", rows)
    return category_stats(rows)


def category_stats(rows):
    """TTFT over every successful request; decode over those that streamed tokens after the first chunk."""
    ok = [r for r in rows if "error" not in r]
    decoding = [r for r in ok if r["decode_tokens"] > 0 and r["decode_s"] > 0]
    secs = sum(r["decode_s"] for r in decoding)
    return {"decode_tps": round(sum(r["decode_tokens"] for r in decoding) / secs, 3) if secs else None,
            "ttft_ms": summary([r["ttft_ms"] for r in ok]), "requests": len(rows), "ok": len(ok)}
