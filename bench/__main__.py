# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Benchmark a running server: python3 -m bench PART... (see README.md, Benchmarks)."""

import argparse
import json
import os
import sys
import time
import urllib.parse
import uuid

from . import agentx, api, benchy, purrformance, suite
from .run import Run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STANDARD = ("depth", "conc", "suite")
PARTS = {
    "headline": lambda run, args: benchy.headline(run),
    "depth": lambda run, args: benchy.depth(run),
    "conc": lambda run, args: benchy.conc(run, runs=args.conc_runs),
    "suite": lambda run, args: suite.suite(run),
    "purrformance": lambda run, args: purrformance.purrformance(run),
    "agentx": lambda run, args: agentx.agentx(run, args.agents),
}


def parse(argv):
    p = argparse.ArgumentParser(prog="python3 -m bench", description=__doc__)
    p.add_argument("parts", nargs="+", choices=[*PARTS, "standard"], help="standard = depth conc suite")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI API base URL")
    p.add_argument("--model", help="served model name (default: the one the server lists)")
    p.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "dsv4-flash"), help="tokenizer directory")
    p.add_argument("--out", help="output directory (default: bench-runs/<UTC time>)")
    p.add_argument("--tools", default=os.path.join(ROOT, ".bench-venv", "bin"),
                   help="directory with llama-benchy and aiperf (scripts/bench-setup.sh)")
    p.add_argument("--conc-runs", type=int, default=2, help="llama-benchy runs per concurrency level")
    p.add_argument("--agents", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4],
                   help="AgentX concurrent agents, comma-separated")
    args = p.parse_args(argv)
    args.parts = list(dict.fromkeys(x for part in args.parts for x in (STANDARD if part == "standard" else [part])))
    return args


def check_url(url):
    """The URL goes into summary.json: refuse one that carries credentials or a query."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or u.username or u.password or u.query or u.fragment:
        raise SystemExit("--url must be http(s)://host:port/path without credentials, query or fragment")


def run_dir(out):
    """A new, empty output directory: an existing one could hold a previous run's results."""
    if not out:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        out = os.path.join(ROOT, "bench-runs", f"{stamp}-{uuid.uuid4().hex[:6]}")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        os.mkdir(out)
    except FileExistsError:
        raise SystemExit(f"{out} exists; pick a new --out") from None
    return out


def main(argv=None):
    args = parse(argv)
    check_url(args.url)
    model, max_len = api.model_card(args.url, args.model)
    run = Run(url=args.url, model=model, max_len=max_len, tokenizer=args.tokenizer, out=run_dir(args.out),
              tools=args.tools, cache=os.path.join(ROOT, "cache", "bench"), salt=f"bench-{uuid.uuid4().hex}")
    doc = {"url": args.url, "model": model, "max_model_len": max_len, "parts": args.parts,
           "request_body": run.body, "inputs": run.inputs, "metrics": {}, "errors": run.errors}
    for part in args.parts:
        print(f"bench: {part}", file=sys.stderr, flush=True)
        doc["metrics"][part] = PARTS[part](run, args)
        run.save("summary.json", doc)
    print(json.dumps(doc["metrics"], indent=1))
    for e in run.errors:
        print(f"bench: {e}", file=sys.stderr)
    print(f"bench: results in {run.out}", file=sys.stderr)
    return 1 if run.errors else 0


if __name__ == "__main__":
    sys.exit(main())
