# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""What every part shares: the server, the request settings, the output directory and the error list."""

import json
import os
import subprocess
from dataclasses import dataclass, field

from . import api

# Thinking off, greedy. Each run gets its own cache_salt, so it cannot hit an earlier run's cached prefixes.
NO_THINKING = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
DRAFTED = "vllm:spec_decode_num_draft_tokens_total"
DRAFTS = "vllm:spec_decode_num_drafts_total"
CACHE_HITS = "vllm:prefix_cache_hits_total"


@dataclass
class Run:
    url: str
    model: str
    max_len: int
    tokenizer: str
    out: str
    tools: str
    cache: str
    salt: str
    errors: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)  # digests of the downloaded workloads

    @property
    def body(self):
        """Request fields every part sends besides the prompt."""
        return dict(NO_THINKING, temperature=0, cache_salt=self.salt)

    def chat_body(self, prompt, **fields):
        """A streamed request for one user message. Continuous usage gives every chunk a token count, so a request
        cut at a time limit still has one."""
        return dict(self.body, model=self.model, messages=[{"role": "user", "content": prompt}], stream=True,
                    stream_options={"include_usage": True, "continuous_usage_stats": True}, **fields)

    def path(self, name):
        return os.path.join(self.out, name)

    def tool(self, name):
        return os.path.join(self.tools, name)

    def counters(self):
        return api.scrape(api.host_url(self.url) + "/metrics")

    def exec(self, cmd, log_name, timeout_s, env=None):
        """Run a client with its output in log_name; returns its exit code (124 on timeout)."""
        with open(self.path(log_name), "w") as log:
            try:
                return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s, env=env).returncode
            except subprocess.TimeoutExpired:
                self.errors.append(f"{log_name}: no result after {timeout_s} s")
                return 124
            except OSError as e:
                self.errors.append(f"{log_name}: cannot run {cmd[0]}: {e}")
                return 127

    def save(self, name, doc):
        with open(self.path(name), "w") as f:
            json.dump(doc, f, indent=1)


def delta(before, after, name):
    """A counter's growth between two scrapes; None when either lacks it or it went down (the server restarted)."""
    if name not in before or name not in after or after[name] < before[name]:
        return None
    return after[name] - before[name]


def engine_stats(before, after):
    """Draft acceptance, tokens per verification step (the verified token plus the accepted drafts) and
    prefix-cache hits between two counter scrapes."""
    drafted, accepted, steps = (delta(before, after, k) for k in (DRAFTED, ACCEPTED, DRAFTS))
    return {"accept_rate": round(accepted / drafted, 4) if drafted and accepted is not None else None,
            "tokens_per_step": round(1 + accepted / steps, 3) if steps and accepted is not None else None,
            "prefix_cache_hits": delta(before, after, CACHE_HITS)}
