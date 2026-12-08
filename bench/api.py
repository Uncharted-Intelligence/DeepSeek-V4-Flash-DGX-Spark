# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Calls to the OpenAI-compatible server: the model card, Prometheus counters and streamed chat requests."""

import http.client
import json
import math
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

READ_TIMEOUT_S = 600
clock = time.monotonic  # replaced in tests
PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def get_text(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def model_card(base_url, model=None):
    """(model id, max_model_len or None). Without a model name the server must list exactly one."""
    cards = json.loads(get_text(base_url.rstrip("/") + "/models")).get("data") or []
    if model is None and len(cards) != 1:
        raise SystemExit(f"the server lists {len(cards)} models; pass --model")
    card = next((c for c in cards if model in (None, c.get("id"))), None)
    if card is None:
        raise SystemExit(f"the server does not serve {model}")
    return card["id"], card.get("max_model_len")


def host_url(base_url):
    u = urllib.parse.urlsplit(base_url)
    return f"{u.scheme}://{u.netloc}"


def scrape(url):
    """{metric name: value summed over its label sets}, or {} when the page cannot be read."""
    try:
        text = get_text(url, timeout=10)
    except OSError:
        return {}
    out = {}
    for line in text.splitlines():
        m = PROM_LINE.match(line)
        try:
            v = float(m.group(3)) if m else math.nan
        except ValueError:
            continue
        if math.isfinite(v):
            out[m.group(1)] = out.get(m.group(1), 0.0) + v
    return out


@dataclass
class Reply:
    """One streamed chat request. Times are clock() seconds. events are (time, content text, completion tokens so
    far, from that chunk's continuous usage or None). limit_s: the cutoff, if any."""
    t0: float
    limit_s: float = None
    events: list = field(default_factory=list)
    tokens: int = None
    prompt_tokens: int = None
    finish: str = None
    reasoning_chars: int = 0
    done: bool = False
    cut: bool = False
    error: str = None

    def add(self, t, data):
        """Fold one SSE event's data in; True at [DONE]."""
        if data.strip() == b"[DONE]":
            self.done = True
            return True
        chunk = json.loads(data)
        if chunk.get("error"):
            raise ValueError(f"error event in the stream: {json.dumps(chunk['error'])[:300]}")
        usage = chunk.get("usage") or {}
        if usage.get("completion_tokens") is not None:
            self.tokens, self.prompt_tokens = usage["completion_tokens"], usage.get("prompt_tokens")
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            self.reasoning_chars += len(delta.get("reasoning_content") or delta.get("reasoning") or "")
            if delta.get("content"):
                self.events.append((t, delta["content"], usage.get("completion_tokens")))
            self.finish = choice.get("finish_reason") or self.finish
        return False

    @property
    def text(self):
        return "".join(e[1] for e in self.events)

    def timing(self):
        """{ttft_ms, decode_tokens, decode_s, total_s, output_tokens, prompt_tokens, finish}, or {error} for a failed
        request, an answer with reasoning (thinking is on) or one without per-chunk usage. Decode runs from the first
        to the last content chunk and counts the tokens between their usage readings. A cut request's total_s is the
        cutoff."""
        if self.error or not self.events:
            return {"error": self.error or "no content tokens"}
        if self.reasoning_chars or "</think>" in self.text:
            return {"error": "the reply holds reasoning (thinking is on)"}
        (t1, _, n1), (tn, _, nn) = self.events[0], self.events[-1]
        if n1 is None or nn is None or self.tokens is None:
            return {"error": "the server sent no per-chunk usage (continuous_usage_stats)"}
        return {"ttft_ms": (t1 - self.t0) * 1000, "decode_tokens": nn - n1, "decode_s": tn - t1,
                "total_s": self.limit_s if self.cut else tn - self.t0, "output_tokens": self.tokens,
                "prompt_tokens": self.prompt_tokens, "finish": "time_limit" if self.cut else self.finish}


def stream_chat(base_url, body, limit_s=None):
    """POST one streamed chat request and read it until [DONE], an error, or limit_s seconds after sending (the
    limit covers waiting for the headers too). A cut request is closed, which aborts it on the server; only reads
    before the limit count."""
    u = urllib.parse.urlsplit(base_url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port, timeout=min(limit_s or READ_TIMEOUT_S, READ_TIMEOUT_S))
    payload = json.dumps(body).encode()
    reply = Reply(t0=clock(), limit_s=limit_s)
    deadline = reply.t0 + limit_s if limit_s else math.inf
    try:
        conn.request("POST", u.path.rstrip("/") + "/chat/completions", payload,
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        sock = conn.sock  # http.client drops conn.sock once the response says the connection closes
        resp = conn.getresponse()
        if resp.status != 200:
            reply.error = f"HTTP {resp.status}: {resp.read(300).decode(errors='replace')}"
        else:
            read_stream(sock, resp, reply, deadline)
    except TimeoutError as e:  # before the headers, or a read that stalled before the cutoff
        reply.cut = clock() >= deadline
        reply.error = None if reply.cut else f"TimeoutError: {e}"
    except (OSError, http.client.HTTPException, ValueError) as e:
        reply.error = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    return reply


def read_stream(sock, resp, reply, deadline):
    """Fold SSE events into reply until [DONE] or the end of the stream; reply.cut once the deadline passes."""
    parser = SseParser()
    while (read := read_before(sock, resp, deadline)) is not None:
        t, got = read
        if not got:
            reply.error = "the stream ended without [DONE]"
            return
        for data in parser.feed(got):
            if reply.add(t, data):
                return
    reply.cut = True


def read_before(sock, resp, deadline):
    """(time, bytes) of the next read (b"" at the end of the stream), or None once the deadline passes."""
    left = deadline - clock()
    if left <= 0:
        return None
    sock.settimeout(min(left, READ_TIMEOUT_S))
    try:
        got = resp.read1(65536)
    except TimeoutError:
        if clock() < deadline:
            raise
        return None
    t = clock()
    return (t, got) if t < deadline else None


class SseParser:
    """Splits a byte stream into server-sent events and returns each event's data (its data fields, joined)."""

    def __init__(self):
        self.buf = b""

    def feed(self, got):
        *events, self.buf = (self.buf + got).replace(b"\r\n", b"\n").split(b"\n\n")
        lines = (event.split(b"\n") for event in events)
        datas = (b"\n".join(_field(x) for x in event if x.startswith(b"data:")) for event in lines)
        return [d for d in datas if d]


def _field(line):
    value = line[5:]
    return value[1:] if value.startswith(b" ") else value
