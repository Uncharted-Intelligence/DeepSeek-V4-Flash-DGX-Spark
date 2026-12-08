import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from helpers import ROOT

sys.path.insert(0, str(ROOT))
from bench import __main__ as cli, agentx, api, benchy, files, purrformance, stats as bench_stats, suite  # noqa: E402
from bench.run import Run, engine_stats  # noqa: E402
from bench.stats import percentile, summary, t_crit_95  # noqa: E402


class FakeServer(BaseHTTPRequestHandler):
    """An idle OpenAI-style server: GET /metrics, and POST streams `tokens` content chunks with continuous usage.
    Each POST's path and body go to `requests`."""
    tokens, requests = 5, []

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b"vllm:num_requests_running 0\nvllm:num_requests_waiting 0\nvllm:prefix_cache_hits_total 0\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(self.tokens):
            finish = "stop" if i == self.tokens - 1 else None
            chunk = {"choices": [{"delta": {"content": "a"}, "finish_reason": finish}],
                     "usage": {"prompt_tokens": 7, "completion_tokens": i + 1}}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\r\n\r\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Server:
    def __init__(self):
        self.handler = type("Handler", (FakeServer,), {"requests": []})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeResponse:
    """read1 returns the next fragment and advances the clock by `step` seconds."""

    def __init__(self, clock, fragments, step):
        self.clock, self.fragments, self.step = clock, list(fragments), step

    def read1(self, _):
        self.clock.now += self.step
        return self.fragments.pop(0) if self.fragments else b""


class FakeSocket:
    def settimeout(self, _):
        pass


def chunk(tokens):
    return b'data: {"choices": [{"delta": {"content": "a"}}], "usage": {"completion_tokens": %d}}\n\n' % tokens


def make_run(tmp, url="http://127.0.0.1:1/v1"):
    return Run(url=url, model="m", max_len=40000, tokenizer="t", out=tmp, tools=tmp, cache=tmp, salt="s")


def events(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class TempTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)


class StatsTest(unittest.TestCase):
    def test_summary(self):
        s = summary([1.0, 2.0, 9.0, float("nan")])
        self.assertEqual((s["mean"], s["median"], s["min"], s["max"], s["n"]), (4.0, 2.0, 1.0, 9.0, 3))
        self.assertEqual(s["sd"], round(19 ** 0.5, 3))
        self.assertEqual(s["ci95"], round(t_crit_95(2) * 19 ** 0.5 / 3 ** 0.5, 3))
        self.assertEqual(s["ci95"], 10.828)
        self.assertIsNone(summary([]))
        self.assertIsNone(summary([5])["sd"])

    def test_t_crit_95_stdlib_and_scipy_paths(self):
        expected = {
            1: 12.706204736174696,
            2: 4.302652729749464,
            5: 2.570581835636315,
            10: 2.228138851986276,
            30: 2.042272456301235,
            60: 2.000297822014262,
            1000: 1.962339080826418,
            10**9: 1.9599639869123244,
        }
        with mock.patch.object(bench_stats, "_scipy_stats", None):
            for df, ref in expected.items():
                self.assertAlmostEqual(t_crit_95(df), ref, places=12)
                self.assertAlmostEqual(bench_stats._t_crit_95_stdlib(df), ref, places=12)
            with self.assertRaises(ValueError):
                t_crit_95(0)

        calls = []

        class StubT:
            @staticmethod
            def ppf(q, df):
                calls.append((q, df))
                return expected[df]

        class StubScipy:
            t = StubT()

        with mock.patch.object(bench_stats, "_scipy_stats", StubScipy()):
            for df in (1, 2, 5, 10, 30, 60):
                self.assertEqual(t_crit_95(df), expected[df])
            with self.assertRaises(ValueError):
                t_crit_95(0)
        self.assertEqual(calls, [(0.975, df) for df in (1, 2, 5, 10, 30, 60)])

    def test_percentile(self):
        self.assertEqual(percentile(list(range(1, 101)), 99), 99)
        self.assertIsNone(percentile([], 50))

    def test_engine_stats(self):
        before = {"vllm:spec_decode_num_draft_tokens_total": 100, "vllm:spec_decode_num_accepted_tokens_total": 50,
                  "vllm:spec_decode_num_drafts_total": 20, "vllm:prefix_cache_hits_total": 5}
        after = {"vllm:spec_decode_num_draft_tokens_total": 200, "vllm:spec_decode_num_accepted_tokens_total": 110,
                 "vllm:spec_decode_num_drafts_total": 40, "vllm:prefix_cache_hits_total": 1}
        self.assertEqual(engine_stats(before, after),
                         {"accept_rate": 0.6, "tokens_per_step": 4.0, "prefix_cache_hits": None})
        self.assertIsNone(engine_stats({}, after)["accept_rate"])


class StreamTest(unittest.TestCase):
    def test_sse_framing(self):
        parser = api.SseParser()
        self.assertEqual(parser.feed(b"data: a\r"), [])
        self.assertEqual(parser.feed(b"\n\r\n: comment\n\ndata:b\ndata: c\n\nda"), [b"a", b"b\nc"])
        self.assertEqual(parser.feed(b"ta: [DONE]\n\n"), [b"[DONE]"])

    def read(self, fragments, step, deadline):
        clock = FakeClock()
        with mock.patch.object(api, "clock", clock):
            reply = api.Reply(t0=0.0, limit_s=deadline)
            api.read_stream(FakeSocket(), FakeResponse(clock, fragments, step), reply, deadline)
        return reply

    def test_cut_at_deadline(self):
        reply = self.read([chunk(i) for i in range(1, 9)], 0.25, 0.9)
        self.assertTrue(reply.cut)
        self.assertEqual([(e[0], e[2]) for e in reply.events], [(0.25, 1), (0.5, 2), (0.75, 3)])
        self.assertEqual(reply.timing()["total_s"], 0.9)

    def test_end_without_done(self):
        self.assertEqual(self.read([chunk(1)], 0.1, float("inf")).error, "the stream ended without [DONE]")

    def test_timing_counts_tokens_between_usage_readings(self):
        reply = self.read([chunk(3), chunk(4), b"data: [DONE]\n\n"], 1.0, float("inf"))
        t = reply.timing()
        self.assertEqual((t["ttft_ms"], t["decode_tokens"], t["decode_s"], t["output_tokens"]), (1000.0, 1, 1.0, 4))

    def test_server_reply(self):
        server = Server()
        self.addCleanup(server.close)
        reply = api.stream_chat(server.url, {"x": 1})
        self.assertEqual((reply.text, reply.tokens, reply.prompt_tokens, reply.finish), ("aaaaa", 5, 7, "stop"))
        self.assertTrue(reply.done)
        self.assertEqual(server.handler.requests, [("/v1/chat/completions", {"x": 1})])


class BenchyTest(TempTest):
    def test_decode_window(self):
        rows = [{"type": "request_start", "request_id": i, "context_size": 0, "concurrency": 2, "run_index": 0}
                for i in (1, 2)]
        rows += [{"type": "request_first_token", "request_id": 1, "ts": 0.0},
                 {"type": "request_first_token", "request_id": 2, "ts": 1.0}]
        rows += [{"type": "tokens", "request_id": 1, "ts": t, "count": 2} for t in (0.0, 1.0, 2.0, 3.0)]
        rows += [{"type": "tokens", "request_id": 2, "ts": t, "count": 1} for t in (1.0, 2.0, 3.0, 4.0)]
        rows += [{"type": "request_end", "request_id": i, "ts": 9.0, "total_tokens": 8} for i in (1, 2)]
        # window 1..3 s (request 1's last token, not its end): 2 + 2 from request 1, 1 + 1 from request 2
        reqs = benchy.read_progress(events(self.tmp / "p.jsonl", rows))
        self.assertEqual(benchy.decode_windows(reqs), {2: [3.0]})
        rows.append({"type": "tokens", "request_id": 2, "ts": 2.5, "count": 1, "estimated": True})
        self.assertEqual(benchy.decode_windows(benchy.read_progress(events(self.tmp / "p.jsonl", rows))), {})

    def test_incomplete_points(self):
        rows = [{"type": "request_start", "request_id": i, "context_size": 0, "concurrency": 1} for i in (1, 2, 3)]
        rows += [{"type": "request_end", "request_id": 1, "total_tokens": 128},
                 {"type": "request_end", "request_id": 2, "total_tokens": 7}]
        reqs = benchy.read_progress(events(self.tmp / "p.jsonl", rows))
        self.assertEqual(benchy.incomplete_points(reqs, {(0, 1), (4096, 1)}, 2),
                         {(0, 1): "3 of 2 requests", (4096, 1): "0 of 2 requests"})
        self.assertEqual(benchy.incomplete_points(reqs, {(0, 1)}, 3), {(0, 1): "requests with other than 128 tokens"})

    def test_depth_command(self):
        run = make_run(str(self.tmp))
        calls = []

        def fake_exec(cmd, log, timeout_s, env=None):
            calls.append(cmd)
            result = cmd[cmd.index("--save-result") + 1]
            Path(result).write_text(json.dumps({"benchmarks": [
                {"context_size": 4096, "concurrency": 1, "tg_req_throughput": {"values": [10.0, 20.0, 60.0]},
                 "e2e_ttft": {"values": [5.0, 6.0, 7.0]}}]}))
            starts = [{"type": "request_start", "request_id": i, "context_size": d, "concurrency": 1}
                      for i, d in enumerate([0, 4096, 16384, 32768] * 3)]
            ends = [{"type": "request_end", "request_id": i, "total_tokens": 128} for i in range(12)]
            events(Path(cmd[cmd.index("--emit-progress") + 1]), starts + ends)
            return 0
        with mock.patch.object(benchy, "check_tokenizer"), mock.patch.object(benchy, "book_text", return_value=b""), \
                mock.patch.object(run, "exec", fake_exec):
            out = benchy.depth(run)
        cmd = calls[0]
        self.assertEqual(cmd[cmd.index("--depth") + 1:cmd.index("--concurrency")], ["0", "4096", "16384", "32768"])
        extra = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--extra-body"]
        self.assertIn("cache_salt=s", extra)
        self.assertIn('chat_template_kwargs={"enable_thinking": false}', extra)
        self.assertEqual(out["decode_tps"]["4096"]["mean"], 30.0)
        self.assertEqual(out["decode_tps"]["4096"]["median"], 20.0)
        self.assertEqual(run.errors, [])

    def test_extra_body(self):
        self.assertEqual(benchy.extra_body_args({"a": "x", "b": {"c": False}}),
                         ["--extra-body", "a=x", "--extra-body", 'b={"c": false}'])
        with self.assertRaises(ValueError):
            benchy.extra_body_args({"a": [1, 2]})

    def test_conc_aggregates_per_stream_by_run(self):
        run = make_run(str(self.tmp))

        def fake_exec(cmd, log, timeout_s, env=None):
            result = cmd[cmd.index("--save-result") + 1]
            Path(result).write_text(json.dumps({"benchmarks": [
                {"context_size": 0, "concurrency": 1,
                 "tg_throughput": {"values": [10.0, 14.0]},
                 "tg_req_throughput": {"values": [10.0, 14.0]}},
                {"context_size": 0, "concurrency": 8,
                 "tg_throughput": {"values": [64.0, 96.0]},
                 "tg_req_throughput": {"values": [8.0] * 8 + [12.0] * 8}},
            ]}))
            reqs = [(1, r) for r in range(2)] + [(8, r) for r in range(2) for _ in range(8)]
            starts = [{"type": "request_start", "request_id": rid, "context_size": 0,
                       "concurrency": c, "run_index": r} for rid, (c, r) in enumerate(reqs)]
            ends = [{"type": "request_end", "request_id": rid, "total_tokens": 128} for rid in range(len(reqs))]
            events(Path(cmd[cmd.index("--emit-progress") + 1]), starts + ends)
            return 0

        with mock.patch.object(benchy, "check_tokenizer"), mock.patch.object(benchy, "book_text", return_value=b""), \
                mock.patch.object(run, "exec", fake_exec):
            out = benchy.conc(run, levels=(1, 8), runs=2)

        self.assertEqual(run.errors, [])
        self.assertEqual(out["8"]["per_stream_tps"],
                         {"mean": 10.0, "median": 10.0, "sd": 2.828, "ci95": 25.412, "n": 2, "min": 8.0, "max": 12.0})
        self.assertEqual(out["8"]["agg_tps"],
                         {"mean": 80.0, "median": 80.0, "sd": 22.627, "ci95": 203.299, "n": 2, "min": 64.0, "max": 96.0})
        self.assertEqual(out["1"]["per_stream_tps"],
                         {"mean": 12.0, "median": 12.0, "sd": 2.828, "ci95": 25.412, "n": 2, "min": 10.0, "max": 14.0})
        self.assertEqual(out["1"]["agg_tps"], out["1"]["per_stream_tps"])

    def test_run_means_edge_cases(self):
        for bad_metric in (None, [], "x", {}, {"values": None}, {"values": "bad"}, {"values": (8.0, 12.0)}):
            self.assertIsNone(benchy._run_means(bad_metric, 2, 2))
        for bad_n in (0, -1, True, False, 1.5, "2"):
            self.assertIsNone(benchy._run_means({"values": [8.0, 12.0]}, bad_n, 1))
            self.assertIsNone(benchy._run_means({"values": [8.0, 12.0]}, 1, bad_n))
        self.assertIsNone(benchy._run_means({"values": [8.0] * 7 + [12.0] * 8}, 8, 2))
        self.assertIsNone(benchy._run_means({"values": [8.0] * 17}, 8, 2))
        for bad_val in (float("nan"), float("inf"), float("-inf"), None, "8.0", True):
            self.assertEqual(
                benchy._run_means({"values": [8.0, 8.0, 12.0, bad_val]}, 2, 2),
                {"mean": 8.0, "median": 8.0, "sd": None, "ci95": None, "n": 1, "min": 8.0, "max": 8.0},
            )
        self.assertIsNone(benchy._run_means({"values": [8.0, float("nan"), 12.0, float("inf")]}, 2, 2))
        self.assertEqual(
            benchy._run_means({"values": [8.0, 12.0]}, 1, 2),
            {"mean": 10.0, "median": 10.0, "sd": 2.828, "ci95": 25.412, "n": 2, "min": 8.0, "max": 12.0},
        )


class EntryTest(TempTest):
    def setUp(self):
        super().setUp()
        self.server = Server()
        self.addCleanup(self.server.close)
        self.run_ = make_run(str(self.tmp), self.server.url)

    def bodies(self):
        return [body for _, body in self.server.handler.requests]

    def test_suite_category(self):
        out = suite.category(self.run_, "code", ["p1", "p2"])
        self.assertEqual((out["requests"], out["ok"], self.run_.errors), (2, 2, []))
        body = self.bodies()[0]
        self.assertEqual(body["messages"], [{"role": "user", "content": "p1"}])
        self.assertEqual((body["max_completion_tokens"], body["temperature"], body["cache_salt"]),
                         (suite.OUTPUT_TOKENS, 0, "s"))
        self.assertEqual((body["reasoning_effort"], body["chat_template_kwargs"]), ("none", {"enable_thinking": False}))
        self.assertTrue(body["stream"] and body["stream_options"]["continuous_usage_stats"])

    def test_purrformance(self):
        out = purrformance.purrformance(self.run_)
        self.assertEqual((out["runs"], out["ok"], out["engine"]["prefix_cache_hits"]), (purrformance.RUNS,) * 2 + (0,))
        bodies = self.bodies()
        self.assertEqual(len(bodies), purrformance.WARMUPS + purrformance.RUNS)
        self.assertEqual(len({b["cache_salt"] for b in bodies}), len(bodies))
        self.assertEqual(bodies[0]["messages"][0]["content"], purrformance.load_prompt())
        self.assertNotIn("max_completion_tokens", bodies[0])
        self.assertEqual((bodies[0]["seed"], bodies[0]["temperature"]), (purrformance.SEED, 0))


class PartsTest(TempTest):
    def test_category_stats(self):
        rows = [{"ttft_ms": 1000.0, "decode_tokens": 0, "decode_s": 0.0},
                {"ttft_ms": 10000.0, "decode_tokens": 30, "decode_s": 1.0},
                {"ttft_ms": 4000.0, "decode_tokens": 10, "decode_s": 1.0}, {"error": "x"}]
        out = suite.category_stats(rows)
        self.assertEqual((out["decode_tps"], out["ttft_ms"]["mean"], out["ttft_ms"]["median"], out["ok"]),
                         (20.0, 5000.0, 4000.0, 3))

    def test_pick_splits_categories(self):
        qs = [{"category": c, "turns": [f"{c}{i}"]} for c in ("a", "b", "c") for i in range(5)]
        self.assertEqual(suite.pick(qs, ["a", "b", "c"], 4), ["a0", "a1", "b0", "c0"])
        with self.assertRaises(SystemExit):
            suite.pick(qs, ["a"], 6)

    def test_mtp9_reads_prompts_as_literal(self):
        src = b'import os\nPROMPTS = [{"name": "a", "prompt": "p1"}, {"name": "b", "prompt": "p2"}]\nos.exit(1)\n'
        with mock.patch.object(suite, "MTP9_SHA256", hashlib.sha256(src).hexdigest()), \
                mock.patch("urllib.request.urlopen", mock.mock_open(read_data=src)):
            self.assertEqual(suite.mtp9(str(self.tmp)), ["p1", "p2"])

    def test_pinned_checks_every_read(self):
        path = self.tmp / "f"
        with mock.patch("urllib.request.urlopen", mock.mock_open(read_data=b"abc")):
            self.assertEqual(files.pinned(str(path), "u", hashlib.sha256(b"ABC").hexdigest(), bytes.upper), b"ABC")
        path.write_bytes(b"changed")
        with self.assertRaises(SystemExit):
            files.pinned(str(path), "u", hashlib.sha256(b"ABC").hexdigest())

    def test_pinned_path_streams_and_checks_every_read(self):
        path = self.tmp / "traces.jsonl"
        payload = b'{"turn": 1}\n' * 8
        digest = hashlib.sha256(payload).hexdigest()
        with mock.patch("urllib.request.urlopen", mock.mock_open(read_data=payload)) as open_mock:
            self.assertEqual(files.pinned_path(str(path), "u", digest), str(path))
            self.assertEqual(files.pinned_path(str(path), "u", digest), str(path))
        self.assertEqual(open_mock.call_count, 1)
        path.write_bytes(b"corrupted")
        with self.assertRaises(SystemExit):
            files.pinned_path(str(path), "u", digest)

        bad_path = self.tmp / "bad.jsonl"
        with mock.patch("urllib.request.urlopen", mock.mock_open(read_data=b"wrong")):
            with self.assertRaises(SystemExit):
                files.pinned_path(str(bad_path), "u", digest)
        self.assertFalse(bad_path.exists())

    def test_purrformance_row(self):
        self.assertTrue(purrformance.load_prompt().startswith("It is requested"))
        reply = api.Reply(t0=0.0, limit_s=60.0, events=[(0.5, "a", 3), (2.0, "b", 20)], tokens=20, prompt_tokens=100,
                          cut=True)
        row = purrformance.analyze(reply)
        self.assertEqual((row["ttft_ms"], row["decode_tps"], row["total_s"], row["finish"]),
                         (500.0, 17 / 1.5, 60.0, "time_limit"))
        self.assertEqual(row["e2e_tps"], 20 / 60)
        thinking = api.Reply(t0=0.0, events=[(1.0, "</think>", 1)], tokens=1)
        self.assertIn("error", purrformance.analyze(thinking))

    def test_agentx(self):
        doc = {"output_token_throughput": {"avg": 10.0}, "request_count": {"avg": 5}, "error_request_count": {"avg": 0},
               "is_complete": True, "aiperf_version": agentx.AIPERF_VERSION,
               "overall_usage_prompt_cache_read_pct": {"avg": 80.0}, "metadata": {"submission_valid": True}}
        p = agentx.metrics(doc)
        p["engine"] = {"prefix_cache_hits": 0}
        self.assertEqual(agentx.problems(p, 0), [])
        p["valid"], p["invalid_reasons"] = False, ["overflow"]
        self.assertEqual(agentx.problems(p, 0), ["not a valid run: overflow"])
        run = make_run(str(self.tmp), "http://127.0.0.1:1/team/v1")
        run.max_len = agentx.MIN_CONTEXT
        inherited = {"HF_HOME": "/tmp/global-hf", "HF_HUB_CACHE": "/tmp/hub",
                     "HUGGINGFACE_HUB_CACHE": "/tmp/hub2", "HF_DATASETS_CACHE": "/tmp/ds",
                     "HF_ASSETS_CACHE": "/tmp/assets"}
        with mock.patch.dict(os.environ, inherited), \
                mock.patch.object(run, "exec", return_value=1) as exec_, \
                mock.patch.object(run, "counters", dict):
            agentx.point(run, 2)
        cmd = exec_.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--url") + 1], "http://127.0.0.1:1/team/v1")
        env = exec_.call_args.kwargs["env"]
        expected_hf_home = str(self.tmp / "hf-agentx" / agentx.DATASET_SHA)
        self.assertEqual(env["HF_HOME"], expected_hf_home)
        for var in agentx.HF_CACHE_ENV_OVERRIDES:
            self.assertNotIn(var, env)
        self.assertIn("127.0.0.1", env["NO_PROXY"])

    def test_agentx_check_dataset(self):
        with mock.patch.object(api, "get_text", return_value=json.dumps({"sha": agentx.DATASET_SHA})):
            self.assertEqual(agentx.check_dataset(), agentx.DATASET_SHA)
        with mock.patch.object(api, "get_text", return_value=json.dumps({"sha": "0" * 40})):
            with self.assertRaises(SystemExit):
                agentx.check_dataset()

    def test_agentx_workflow_checks_before_and_after(self):
        run = make_run(str(self.tmp), "http://127.0.0.1:1/v1")
        run.max_len = agentx.MIN_CONTEXT
        trace_bytes = b'{"id": 1}\n'
        trace_sha = hashlib.sha256(trace_bytes).hexdigest()
        order = []

        def fake_get_text(url, timeout=60):
            order.append(("check", url))
            return json.dumps({"sha": agentx.DATASET_SHA})

        def fake_point(r, n):
            order.append(("point", n))
            return {"ok": True}

        with mock.patch.object(agentx, "TRACES_SHA256", trace_sha), \
                mock.patch.object(api, "get_text", side_effect=fake_get_text), \
                mock.patch("urllib.request.urlopen", mock.mock_open(read_data=trace_bytes)) as open_mock, \
                mock.patch.object(agentx, "point", side_effect=fake_point):
            out = agentx.agentx(run, agents=(1, 4))

        self.assertEqual(out, {"1": {"ok": True}, "4": {"ok": True}})
        self.assertEqual(order, [
            ("check", f"https://huggingface.co/api/datasets/{agentx.DATASET_REPO}"),
            ("point", 1),
            ("point", 4),
            ("check", f"https://huggingface.co/api/datasets/{agentx.DATASET_REPO}"),
        ])
        self.assertEqual(open_mock.call_args.args[0], agentx.TRACES_URL)
        self.assertEqual(run.inputs["agentx_dataset"], f"{agentx.DATASET_REPO}@{agentx.DATASET_SHA}")
        self.assertEqual(run.inputs["agentx_traces_sha256"], trace_sha)

        # Post-run check detects if upstream main moved during execution.
        responses = iter([json.dumps({"sha": agentx.DATASET_SHA}), json.dumps({"sha": "f" * 40})])
        with mock.patch.object(agentx, "TRACES_SHA256", trace_sha), \
                mock.patch.object(api, "get_text", side_effect=lambda *_, **__: next(responses)), \
                mock.patch.object(agentx, "point", return_value={"ok": True}):
            with self.assertRaises(SystemExit):
                agentx.agentx(run, agents=(1,))

    def test_agentx_verify_hf_cache(self):
        trace_bytes = b'{"session": "abc"}\n'
        trace_sha = hashlib.sha256(trace_bytes).hexdigest()
        export_doc = {"output_token_throughput": {"avg": 10.0}, "request_count": {"avg": 5},
                      "error_request_count": {"avg": 0}, "is_complete": True,
                      "aiperf_version": agentx.AIPERF_VERSION,
                      "overall_usage_prompt_cache_read_pct": {"avg": 80.0},
                      "metadata": {"submission_valid": True}}

        def write_hf_cache(hf_home, ref_sha, data):
            repo_dir = Path(hf_home) / "hub" / "datasets--semianalysisai--cc-traces-weka-062126-256k"
            (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
            (repo_dir / "refs" / "main").write_text(ref_sha + "\n")
            snap = repo_dir / "snapshots" / ref_sha
            snap.mkdir(parents=True, exist_ok=True)
            blob_dir = repo_dir / "blobs"
            blob_dir.mkdir(parents=True, exist_ok=True)
            blob = blob_dir / "trace-blob"
            blob.write_bytes(data)
            link = snap / "traces.jsonl"
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(blob)

        with mock.patch.object(agentx, "TRACES_SHA256", trace_sha):
            # Clean matching cache via point()
            run_ok = make_run(str(self.tmp / "ok"), "http://127.0.0.1:1/v1")
            Path(run_ok.out).mkdir(parents=True, exist_ok=True)
            run_ok.max_len = agentx.MIN_CONTEXT

            def exec_ok(cmd, log, timeout_s, env=None):
                write_hf_cache(env["HF_HOME"], agentx.DATASET_SHA, trace_bytes)
                art = Path(cmd[cmd.index("--output-artifact-dir") + 1])
                art.mkdir(parents=True, exist_ok=True)
                (art / "profile_export_aiperf.json").write_text(json.dumps(export_doc))
                return 0

            with mock.patch.object(run_ok, "exec", exec_ok), mock.patch.object(run_ok, "counters", dict):
                out = agentx.point(run_ok, 1)
            self.assertIsNotNone(out)
            self.assertEqual(run_ok.errors, [])

            # Mismatched refs/main
            bad_ref = self.tmp / "bad-ref"
            write_hf_cache(bad_ref, "1" * 40, trace_bytes)
            issues_ref = agentx.verify_hf_cache(str(bad_ref))
            self.assertEqual(len(issues_ref), 1)
            self.assertIn("refs/main", issues_ref[0])

            # Corrupted traces.jsonl reported in run.errors
            run_corrupt = make_run(str(self.tmp / "corrupt"), "http://127.0.0.1:1/v1")
            Path(run_corrupt.out).mkdir(parents=True, exist_ok=True)
            run_corrupt.max_len = agentx.MIN_CONTEXT

            def exec_corrupt(cmd, log, timeout_s, env=None):
                write_hf_cache(env["HF_HOME"], agentx.DATASET_SHA, b"tampered")
                return 0

            with mock.patch.object(run_corrupt, "exec", exec_corrupt), mock.patch.object(run_corrupt, "counters", dict):
                agentx.point(run_corrupt, 2)
            self.assertTrue(any("traces.jsonl" in e and "sha256" in e for e in run_corrupt.errors), run_corrupt.errors)

    def test_cli(self):
        self.assertEqual(cli.parse(["headline", "standard", "conc"]).parts, ["headline", "depth", "conc", "suite"])
        self.assertEqual(cli.parse(["agentx", "--agents", "1,2"]).agents, [1, 2])
        for url in ("http://u:p@host/v1", "http://host/v1?key=x", "ftp://host/v1"):
            with self.assertRaises(SystemExit):
                cli.check_url(url)
        out = self.tmp / "run"
        self.assertEqual(cli.run_dir(str(out)), str(out))
        with self.assertRaises(SystemExit):
            cli.run_dir(str(out))


if __name__ == "__main__":
    unittest.main()
