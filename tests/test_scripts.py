import hashlib
import os
import shlex
import shutil
import tempfile
import unittest
from pathlib import Path

from helpers import ROOT, SCRIPTS, read_env, run

# A fake docker: logs each call, has no containers or images, and once "run"
# has been called the server is running and curl gets an answer.
FAKE_DOCKER = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
case "$1" in
  image) exit 1 ;;
  run) touch "$FAKE_LOG.up" ;;
  inspect) echo true ;;
esac
"""
FAKE_CURL = """#!/usr/bin/env bash
echo "curl $*" >> "$FAKE_LOG"
[[ -e $FAKE_LOG.up ]]
"""
FAKE_SERVE = """#!/usr/bin/env python3
import json, sys
print(json.dumps(sys.argv[1:]))
"""


class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        for name, body in (
            ("docker", FAKE_DOCKER),
            ("curl", FAKE_CURL),
            ("dsv4-serve", FAKE_SERVE),
        ):
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.log = self.tmp / "log"
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
        }
        (self.tmp / "model").mkdir()

    def filled(self, example, **values):
        text = (ROOT / "configs" / example).read_text()
        text = text.replace("MODEL_DIR=models/dsv4-flash", f"MODEL_DIR={self.tmp / 'model'}")
        text = text.replace("CACHE_DIR=cache", f"CACHE_DIR={self.tmp / 'cache'}")
        for name, value in values.items():
            text = text.replace(f"<{name}>", str(value))
        path = self.tmp / "run.env"
        path.write_text(text)
        return path

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_start_refuses_placeholders(self):
        env_file = self.filled("tp2.env.example")
        result = run([SCRIPTS / "start.sh", env_file], self.env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fill in these values", result.stderr)
        self.assertIn("RENDEZVOUS", result.stderr)
        self.assertNotIn("<rank0-ip-port>", result.stderr)
        self.assertFalse(any(c.startswith("run") for c in self.calls()))

    def test_build_uses_locked_inputs(self):
        lock = dict(read_env(ROOT / "upstream.lock"))
        result = run([SCRIPTS / "build.sh"], self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        builds = [c for c in self.calls() if c.startswith("build ")]
        self.assertEqual(len(builds), 1)
        build_cmd = builds[0]
        self.assertIn("-t dsv4-recipe:latest", build_cmd)
        self.assertIn(f"--build-arg CUDA_DEVEL_IMAGE={lock['CUDA_DEVEL_IMAGE']}", build_cmd)
        self.assertIn(f"--build-arg CUDA_RUNTIME_IMAGE={lock['CUDA_RUNTIME_IMAGE']}", build_cmd)
        self.assertIn("--build-arg DSV4_CUDA_ARCH=sm_121a", build_cmd)
        self.assertTrue(build_cmd.endswith(str(ROOT)))

    def test_build_respects_tag_and_cuda_arch(self):
        result = run(
            [SCRIPTS / "build.sh", "dsv4-serve:custom"],
            {**self.env, "DSV4_CUDA_ARCH": "sm_121"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        build_cmd = next(c for c in self.calls() if c.startswith("build "))
        self.assertIn("-t dsv4-serve:custom", build_cmd)
        self.assertIn("--build-arg DSV4_CUDA_ARCH=sm_121", build_cmd)

    def test_start_tp1_runs_and_waits_for_health(self):
        env = {**self.env, "INFINIBAND_DEV": str(self.tmp / "no-ib")}
        result = run([SCRIPTS / "start.sh", self.filled("tp1.env.example")], env)
        self.assertEqual(result.returncode, 0, result.stderr)
        docker_run = next(c for c in self.calls() if c.startswith("run "))
        for arg in (
            "--gpus all",
            "--network host",
            "--ipc host",
            "--env-file",
            f"{self.tmp / 'model'}:/models/dsv4:ro",
            "MODEL_PATH=/models/dsv4",
        ):
            self.assertIn(arg, docker_run)
        self.assertNotIn("--shm-size", docker_run)
        self.assertNotIn("/dev/infiniband", docker_run)
        self.assertNotIn("--no-enable-prefix-caching", docker_run)
        self.assertTrue(docker_run.endswith("dsv4-recipe:latest"))
        self.assertIn(
            "curl -fs --noproxy * -m 10 -o /dev/null http://127.0.0.1:8000/health",
            self.calls(),
        )
        self.assertIn("ready: http://127.0.0.1:8000/v1", result.stdout)

    def test_start_tp2_worker_does_not_wait(self):
        ib = self.tmp / "ib"
        ib.mkdir()
        env_file = self.filled(
            "tp2.env.example",
            **{
                "0-or-1": 1,
                "rank0-ip-port": "head:25000",
                "hca-list": "mlx5_0",
                "gid-index": 3,
            },
        )
        result = run([SCRIPTS / "start.sh", env_file], {**self.env, "INFINIBAND_DEV": str(ib)})
        self.assertEqual(result.returncode, 0, result.stderr)
        docker_run = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn(f"--device {ib}:/dev/infiniband", docker_run)
        self.assertIn("docker logs -f", result.stdout)
        self.assertFalse(any(c.startswith("curl") for c in self.calls()))

    def test_start_requires_rendezvous_when_tp_gt_1(self):
        ib = self.tmp / "ib"
        ib.mkdir()
        env_file = self.filled(
            "tp2.env.example",
            **{
                "0-or-1": 0,
                "rank0-ip-port": "head:25000",
                "hca-list": "mlx5_0",
                "gid-index": 3,
            },
        )
        env_file.write_text(
            "\n".join(
                l for l in env_file.read_text().splitlines() if not l.startswith("RENDEZVOUS=")
            )
        )
        result = run([SCRIPTS / "start.sh", env_file], {**self.env, "INFINIBAND_DEV": str(ib)})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RENDEZVOUS is not set", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_relative_paths_are_inside_the_repo(self):
        env_file = self.filled("tp1.env.example")
        env_file.write_text(
            env_file.read_text().replace(
                f"MODEL_DIR={self.tmp / 'model'}", "MODEL_DIR=no-such-dir"
            )
        )
        result = run([SCRIPTS / "start.sh", env_file], self.env, cwd=self.tmp)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"MODEL_DIR not found: {ROOT / 'no-such-dir'}", result.stderr)

    def test_start_fails_on_missing_key(self):
        env_file = self.filled("tp1.env.example")
        env_file.write_text(
            "\n".join(
                l for l in env_file.read_text().splitlines() if not l.startswith("CACHE_DIR=")
            )
        )
        result = run([SCRIPTS / "start.sh", env_file], self.env, cwd=self.tmp)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CACHE_DIR is not set", result.stderr)
        self.assertFalse(any(c.startswith("run ") for c in self.calls()))

    def test_start_refuses_when_port_is_taken(self):
        (self.tmp / "log.up").touch()
        result = run([SCRIPTS / "start.sh", self.filled("tp1.env.example")], self.env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already answers", result.stderr)
        self.assertFalse(any(c.startswith("run ") for c in self.calls()))

    def test_start_rejects_bad_rank(self):
        env_file = self.filled(
            "tp2.env.example",
            **{
                "0-or-1": "a[$(touch pwned)]",
                "rank0-ip-port": "head:25000",
                "hca-list": "mlx5_0",
                "gid-index": 3,
            },
        )
        result = run([SCRIPTS / "start.sh", env_file], self.env, cwd=self.tmp)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.tmp / "pwned").exists())
        self.assertFalse(any(c.startswith("run ") for c in self.calls()))

    def test_entrypoint_builds_args_and_handles_wfmt_and_overrides(self):
        import json

        model_dir = self.tmp / "model"
        (model_dir / "fp6").mkdir()
        (model_dir / "fp6/wfmt.json").write_text("{}")

        base_env = {**self.env, "MODEL_PATH": str(model_dir)}
        res = run([SCRIPTS / "entrypoint.sh"], base_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        argv = json.loads(res.stdout)
        self.assertEqual(
            argv,
            [
                "--model-dir",
                str(model_dir),
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--served-model-name",
                "deepseek-v4-flash",
                "--wfmt",
                str(model_dir / "fp6/wfmt.json"),
            ],
        )

        # DSV4_FP6=off / OFF / 0 / false skips --wfmt.
        for off_val in ("off", "OFF", "0", "false", "FALSE"):
            res_off = run([SCRIPTS / "entrypoint.sh"], {**base_env, "DSV4_FP6": off_val})
            self.assertEqual(res_off.returncode, 0, res_off.stderr)
            self.assertNotIn("--wfmt", json.loads(res_off.stdout), off_val)

        # TP2 env vars, extra flags, and CLI override for --port.
        tp2_env = {
            **base_env,
            "DSV4_HOST": "0.0.0.0",
            "DSV4_PORT": "8000",
            "TP_SIZE": "2",
            "TP_RANK": "1",
            "RENDEZVOUS": "head:25000",
            "MAX_MODEL_LEN": "262144",
            "MAX_NUM_SEQS": "8",
            "DSV4_ROCE_HCAS": "mlx5_0,mlx5_1",
            "DSV4_ROCE_GID_INDEX": "3",
        }
        res_tp2 = run(
            [SCRIPTS / "entrypoint.sh", "--port", "9001", "--no-spec"],
            tp2_env,
        )
        self.assertEqual(res_tp2.returncode, 0, res_tp2.stderr)
        argv_tp2 = json.loads(res_tp2.stdout)
        self.assertEqual(argv_tp2.count("--port"), 1)
        self.assertEqual(argv_tp2[argv_tp2.index("--port") + 1], "9001")
        self.assertIn("--tp-size", argv_tp2)
        self.assertEqual(argv_tp2[argv_tp2.index("--tp-size") + 1], "2")
        self.assertEqual(argv_tp2[argv_tp2.index("--tp-rank") + 1], "1")
        self.assertEqual(argv_tp2[argv_tp2.index("--rendezvous") + 1], "head:25000")
        self.assertEqual(argv_tp2[argv_tp2.index("--max-model-len") + 1], "262144")
        self.assertEqual(argv_tp2[argv_tp2.index("--roce-hcas") + 1], "mlx5_0,mlx5_1")
        self.assertEqual(argv_tp2[argv_tp2.index("--roce-gid-index") + 1], "3")
        self.assertIn("--no-spec", argv_tp2)

    def test_entrypoint_model_cli_override_and_missing_fp6_warning(self):
        import json

        dir_a = self.tmp / "dirA"
        (dir_a / "fp6").mkdir(parents=True)
        (dir_a / "fp6/wfmt.json").write_text("{}")

        dir_b = self.tmp / "dirB"
        (dir_b / "fp6").mkdir(parents=True)
        (dir_b / "fp6/wfmt.json").write_text("{}")

        env_a = {**self.env, "MODEL_PATH": str(dir_a)}
        expected_b_wfmt = f"{dir_b}/fp6/wfmt.json"

        override_cases = (
            ["--model-dir", str(dir_b)],
            ["--model", str(dir_b)],
            [f"--model-dir={dir_b}"],
            [f"--model={dir_b}"],
            ["--model-dir", f"{dir_b}/"],
            ["--model", f"{dir_b}///"],
            ["--model-dir", str(dir_a), "--model", str(dir_b)],
        )
        for cli_args in override_cases:
            res = run([SCRIPTS / "entrypoint.sh", *cli_args], env_a)
            self.assertEqual(res.returncode, 0, f"{cli_args}: {res.stderr}")
            argv = json.loads(res.stdout)
            self.assertIn("--wfmt", argv, cli_args)
            wfmt_val = argv[argv.index("--wfmt") + 1]
            self.assertEqual(wfmt_val, expected_b_wfmt, cli_args)
            self.assertNotIn("//", wfmt_val, cli_args)
            self.assertEqual(res.stderr, "", cli_args)

        # CLI override pointing to a model directory without fp6/wfmt.json must
        # NOT fall back to MODEL_PATH's fp6/wfmt.json; it omits --wfmt and warns.
        dir_no_fp6 = self.tmp / "dirB_missing_fp6"
        dir_no_fp6.mkdir()
        res_override_missing = run(
            [SCRIPTS / "entrypoint.sh", "--model-dir", str(dir_no_fp6)], env_a
        )
        self.assertEqual(res_override_missing.returncode, 0, res_override_missing.stderr)
        argv_override_missing = json.loads(res_override_missing.stdout)
        self.assertNotIn("--wfmt", argv_override_missing)
        self.assertIn("warning:", res_override_missing.stderr.lower())
        self.assertIn(f"{dir_no_fp6}/fp6/wfmt.json", res_override_missing.stderr)

        # MODEL_PATH missing fp6/wfmt.json with DSV4_FP6=on omits --wfmt and warns.
        res_env_missing = run(
            [SCRIPTS / "entrypoint.sh"],
            {**self.env, "MODEL_PATH": str(dir_no_fp6), "DSV4_FP6": "on"},
        )
        self.assertEqual(res_env_missing.returncode, 0, res_env_missing.stderr)
        self.assertNotIn("--wfmt", json.loads(res_env_missing.stdout))
        self.assertIn("warning:", res_env_missing.stderr.lower())
        self.assertIn(f"{dir_no_fp6}/fp6/wfmt.json", res_env_missing.stderr)

        # `--` stops CLI scanning so later `--model-dir` does not override wfmt resolution.
        res_dashdash = run(
            [SCRIPTS / "entrypoint.sh", "--", "--model-dir", str(dir_no_fp6)], env_a
        )
        self.assertEqual(res_dashdash.returncode, 0, res_dashdash.stderr)
        argv_dashdash = json.loads(res_dashdash.stdout)
        self.assertIn("--wfmt", argv_dashdash)
        self.assertEqual(argv_dashdash[argv_dashdash.index("--wfmt") + 1], f"{dir_a}/fp6/wfmt.json")

        # Trailing valueless `--model-dir` must not crash under `set -u`.
        res_trailing = run([SCRIPTS / "entrypoint.sh", "--model-dir"], env_a)
        self.assertEqual(res_trailing.returncode, 0, res_trailing.stderr)
        self.assertNotIn("unbound variable", res_trailing.stderr)
        argv_trailing = json.loads(res_trailing.stdout)
        self.assertIn("--wfmt", argv_trailing)
        self.assertEqual(argv_trailing[argv_trailing.index("--wfmt") + 1], f"{dir_a}/fp6/wfmt.json")

    def download_repo(self, name, lock=f"MODEL_REPO=org/model\nMODEL_REVISION={'a' * 40}\n"):
        # A copy of download.sh with its own upstream.lock, so tests don't depend on the real pins.
        repo = self.tmp / name
        (repo / "scripts").mkdir(parents=True)
        for script in ("download.sh", "lib.sh"):
            dst = repo / "scripts" / script
            dst.write_text((SCRIPTS / script).read_text())
            dst.chmod(0o755)
        (repo / "upstream.lock").write_text(lock)
        return repo

    def test_download_refuses_placeholder_repo(self):
        repo = self.download_repo(
            "repo_placeholder", "MODEL_REPO=<hf-repo>\nMODEL_REVISION=<hf-revision>\n"
        )
        result = run([repo / "scripts/download.sh", self.tmp / "weights"], self.env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MODEL_REPO", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_stop_without_container(self):
        result = run([SCRIPTS / "stop.sh"], self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c.startswith(("stop", "rm")) for c in self.calls()))

    def test_start_infiniband_optional_for_tp1_required_for_tp2(self):
        ib = self.tmp / "ib"
        ib.mkdir()
        tp1 = self.filled("tp1.env.example")
        res_with = run([SCRIPTS / "start.sh", tp1], {**self.env, "INFINIBAND_DEV": str(ib)})
        self.assertEqual(res_with.returncode, 0, res_with.stderr)
        docker_run = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn(f"--device {ib}:/dev/infiniband", docker_run)

        self.log.unlink()
        tp2 = self.filled(
            "tp2.env.example",
            **{
                "0-or-1": 1,
                "rank0-ip-port": "head:25000",
                "hca-list": "mlx5_0",
                "gid-index": 3,
            },
        )
        res_missing_tp2 = run(
            [SCRIPTS / "start.sh", tp2], {**self.env, "INFINIBAND_DEV": str(self.tmp / "no-ib")}
        )
        self.assertNotEqual(res_missing_tp2.returncode, 0)
        self.assertIn("not found (required when NNODES=2)", res_missing_tp2.stderr)
        self.assertEqual(self.calls(), [])

    def test_start_timeout_and_rank1_exit_print_logs(self):
        env = {**self.env, "INFINIBAND_DEV": str(self.tmp / "no-ib"), "START_TIMEOUT": "1"}
        (self.tmp / "bin/curl").write_text("#!/usr/bin/env bash\nexit 1\n")
        (self.tmp / "bin/curl").chmod(0o755)
        timeout = run([SCRIPTS / "start.sh", self.filled("tp1.env.example")], env)
        self.assertNotEqual(timeout.returncode, 0)
        self.assertIn("scripts/stop.sh", timeout.stderr)
        self.assertTrue(any(c.startswith("logs --tail 50 ") for c in self.calls()))

        self.log.unlink()
        (self.tmp / "bin/docker").write_text(
            '#!/usr/bin/env bash\necho "$*" >> "$FAKE_LOG"\n'
            "[[ $1 == inspect ]] && echo false\nexit 0\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        ib = self.tmp / "ib"
        ib.mkdir()
        tp2 = self.filled(
            "tp2.env.example",
            **{
                "0-or-1": 1,
                "rank0-ip-port": "head:25000",
                "hca-list": "mlx5_0",
                "gid-index": 3,
            },
        )
        exited = run([SCRIPTS / "start.sh", tp2], {**self.env, "INFINIBAND_DEV": str(ib)})
        self.assertNotEqual(exited.returncode, 0)
        self.assertIn("rank 1 server exited", exited.stderr)
        self.assertTrue(any(c.startswith("logs --tail 50 ") for c in self.calls()))

    def test_check_env_rejects_export_and_quotes(self):
        env = {**self.env, "INFINIBAND_DEV": str(self.tmp / "no-ib")}
        base = self.filled("tp1.env.example").read_text()
        lineno = len(base.splitlines()) + 1
        cases = (
            ("export FOO=s3cr3t-export\n", "expected KEY=value lines", f"{lineno}", ("s3cr3t-export", "FOO")),
            ("  FOO=s3cr3t-indent\n", "expected KEY=value lines", f"{lineno}", ("s3cr3t-indent", "FOO")),
            ("s3cr3t-bare\n", "expected KEY=value lines", f"{lineno}", ("s3cr3t-bare",)),
            ('FOO="s3cr3t-dq"\n', "do not quote values", f"{lineno}: FOO", ("s3cr3t-dq",)),
            ("FOO='s3cr3t-sq'\n", "do not quote values", f"{lineno}: FOO", ("s3cr3t-sq",)),
            ('FOO="s3cr3t-no-nl"', "do not quote values", f"{lineno}: FOO", ("s3cr3t-no-nl",)),
            (
                "FOO=s3cr3t-pre<placeholder>s3cr3t-post\n",
                "fill in these values first",
                f"{lineno}: FOO",
                ("s3cr3t-pre", "<placeholder>", "s3cr3t-post"),
            ),
            ("FOO=s3cr3t-crlf\r\n", "has CRLF line endings", None, ("s3cr3t-crlf", "FOO")),
        )
        for line, msg, expected_loc, secrets in cases:
            env_file = self.tmp / "bad.env"
            env_file.write_bytes((base + line).encode("utf-8"))
            res = run([SCRIPTS / "start.sh", env_file], env)
            self.assertNotEqual(res.returncode, 0, line)
            self.assertIn(msg, res.stderr, line)
            if expected_loc is not None:
                self.assertIn(f"{env_file}:{expected_loc}", res.stderr, line)
            for secret in secrets:
                self.assertNotIn(secret, res.stderr, line)
            self.assertEqual(self.calls(), [])

        multi = self.tmp / "multi.env"
        multi.write_text(base + 'FOO="s3cr3t-one"\nBAR=\'s3cr3t-two\'\n')
        res_multi = run([SCRIPTS / "start.sh", multi], env)
        self.assertNotEqual(res_multi.returncode, 0)
        self.assertIn("do not quote values", res_multi.stderr)
        self.assertIn(f"{multi}:{lineno}: FOO", res_multi.stderr)
        self.assertIn(f"{multi}:{lineno + 1}: BAR", res_multi.stderr)
        self.assertNotIn("s3cr3t-one", res_multi.stderr)
        self.assertNotIn("s3cr3t-two", res_multi.stderr)
        self.assertEqual(self.calls(), [])

    def test_download_env_hf_token_slash_and_cleanup_trap(self):
        repo = self.download_repo("repo")
        (repo / "model.sha256").write_text("")

        bad_slash = run([repo / "scripts/download.sh", "/"], self.env)
        self.assertNotEqual(bad_slash.returncode, 0)
        self.assertIn("cannot be /", bad_slash.stderr)

        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\necho \"$*\" >> \"$FAKE_LOG\"\nexit 1\n")
        (self.tmp / "bin/docker").chmod(0o755)
        res_empty = run(
            [repo / "scripts/download.sh", "models/dsv4"],
            {**self.env, "HF_TOKEN": "", "HF_TOKEN_PATH": str(self.tmp / "no_token")},
        )
        self.assertNotEqual(res_empty.returncode, 0)
        docker_call = next(c for c in self.calls() if c.startswith("run "))
        full_log = self.log.read_text()
        self.assertIn("-e HOME=/tmp -e USER=dsv4", docker_call)
        self.assertIn("HfApi().repo_info", full_log)
        self.assertIn('local_dir="/tmp/out"', full_log)
        self.assertNotIn(" -t ", f" {docker_call} ")
        self.assertNotIn("HF_TOKEN", docker_call)
        self.assertEqual(list((repo / "models").glob(".*.partial.*")), [])

        self.log.unlink()
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            "echo \"$*\" >> \"$FAKE_LOG\"\n"
            "for a in \"$@\"; do\n"
            "  if [[ $a == *:/tmp/out ]]; then touch \"${a%:/tmp/out}/part.bin\"; fi\n"
            "done\n"
            "exit 1\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        res_partial = run([repo / "scripts/download.sh", "models/dsv4"], {**self.env, "HF_TOKEN": "tok-secret"})
        self.assertNotEqual(res_partial.returncode, 0)
        docker_call = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn("-e HF_TOKEN", docker_call)
        self.assertNotIn("tok-secret", docker_call)
        self.assertIn("partial download kept in", res_partial.stderr)
        self.assertEqual(len(list((repo / "models").glob(".dsv4.partial.*"))), 1)

        shutil.rmtree(next((repo / "models").glob(".dsv4.partial.*")))
        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\nkill -TERM $PPID\n")
        (self.tmp / "bin/docker").chmod(0o755)
        res_term = run([repo / "scripts/download.sh", "models/dsv4"], self.env)
        self.assertNotEqual(res_term.returncode, 0)
        self.assertEqual(list((repo / "models").glob(".*.partial.*")), [])

    def test_download_promotes_only_a_full_checked_snapshot(self):
        repo = self.download_repo("repo_dl")
        (repo / "model.sha256").write_text(
            f"{hashlib.sha256(b'weights-data').hexdigest()}  weights.bin\n"
            f"{hashlib.sha256(b'{}').hexdigest()}  fp6/wfmt.json\n"
            f"{hashlib.sha256(b'fp6-data').hexdigest()}  fp6/wfmt-e2m3rel32.safetensors\n"
        )

        def fake_download(with_fp6):
            fp6 = (
                '    mkdir -p "$out/fp6"\n'
                '    printf \'{}\' > "$out/fp6/wfmt.json"\n'
                '    printf \'fp6-data\' > "$out/fp6/wfmt-e2m3rel32.safetensors"\n'
            ) if with_fp6 else ""
            (self.tmp / "bin/docker").write_text(
                "#!/usr/bin/env bash\n"
                'for a in "$@"; do\n'
                "  if [[ $a == *:/tmp/out ]]; then\n"
                "    out=${a%:/tmp/out}\n"
                '    printf \'weights-data\' > "$out/weights.bin"\n'
                f"{fp6}"
                "  fi\n"
                "done\n"
            )
            (self.tmp / "bin/docker").chmod(0o755)

        fake_download(with_fp6=False)
        res_no_fp6 = run([repo / "scripts/download.sh", "models/dsv4-no-fp6"], self.env)
        self.assertNotEqual(res_no_fp6.returncode, 0)
        self.assertFalse((repo / "models/dsv4-no-fp6").exists())
        self.assertIn("partial download kept in", res_no_fp6.stderr)

        fake_download(with_fp6=True)
        res_full = run([repo / "scripts/download.sh", "models/dsv4-full"], self.env)
        self.assertEqual(res_full.returncode, 0, res_full.stderr)
        self.assertTrue((repo / "models/dsv4-full/fp6/wfmt.json").is_file())
        self.assertEqual(list((repo / "models").glob(".dsv4-full.partial.*")), [])

        (repo / "model.sha256").write_text(f"{'0' * 64}  weights.bin\n")
        res_bad = run([repo / "scripts/download.sh", "models/dsv4-bad"], self.env)
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertFalse((repo / "models/dsv4-bad").exists())
        self.assertIn("partial download kept in", res_bad.stderr)
        self.assertEqual(len(list((repo / "models").glob(".dsv4-bad.partial.*"))), 1)

    def test_start_rejects_unsupported_topologies(self):
        ib = self.tmp / "ib"
        ib.mkdir()
        cases = (
            ("2", "1", "0"),
            ("1", "2", "0"),
            ("1", "1", "1"),
            ("3", "3", "0"),
            ("3", "1", "0"),
            ("1", "3", "0"),
        )
        base = self.filled("tp1.env.example").read_text() + "RENDEZVOUS=head:25000\n"
        for ib_dev in (self.tmp / "no-ib", ib):
            env = {**self.env, "INFINIBAND_DEV": str(ib_dev)}
            for tp_size, nnodes, tp_rank in cases:
                text = (
                    base.replace("TP_SIZE=1", f"TP_SIZE={tp_size}")
                    .replace("NNODES=1", f"NNODES={nnodes}")
                    .replace("TP_RANK=0", f"TP_RANK={tp_rank}")
                )
                env_file = self.tmp / f"topo-{tp_size}-{nnodes}-{tp_rank}.env"
                env_file.write_text(text)
                res = run([SCRIPTS / "start.sh", env_file], env)
                self.assertNotEqual(res.returncode, 0, (tp_size, nnodes, tp_rank, ib_dev))
                self.assertIn("unsupported topology", res.stderr, (tp_size, nnodes, tp_rank, ib_dev))
                self.assertEqual(self.calls(), [], (tp_size, nnodes, tp_rank, ib_dev))

    def test_start_validates_dsv4_port_on_rank0(self):
        env = {**self.env, "INFINIBAND_DEV": str(self.tmp / "no-ib")}
        base = self.filled("tp1.env.example").read_text()
        for bad_port in ("0", "65536", "70000", "08", "08000", "99999999999999999999", "abc"):
            env_file = self.tmp / "bad-port.env"
            env_file.write_text(base.replace("DSV4_PORT=8000", f"DSV4_PORT={bad_port}"))
            res = run([SCRIPTS / "start.sh", env_file], env)
            self.assertNotEqual(res.returncode, 0, bad_port)
            self.assertIn("DSV4_PORT must be a valid TCP port", res.stderr, bad_port)
            self.assertNotIn("value too great for base", res.stderr, bad_port)
            self.assertEqual(self.calls(), [], bad_port)

        for good_port in ("1", "65535"):
            for artifact in (self.log, self.tmp / "log.up"):
                if artifact.exists():
                    artifact.unlink()
            env_file = self.tmp / f"good-port-{good_port}.env"
            env_file.write_text(base.replace("DSV4_PORT=8000", f"DSV4_PORT={good_port}"))
            res = run([SCRIPTS / "start.sh", env_file], env)
            self.assertEqual(res.returncode, 0, f"{good_port}: {res.stderr}")
            self.assertIn(f"http://127.0.0.1:{good_port}/health", "\n".join(self.calls()))

    def test_download_resume_clean_and_error_handling(self):
        repo = self.download_repo("repo_rec")
        (repo / "model.sha256").write_text(
            f"{hashlib.sha256(b'weights-data').hexdigest()}  weights.bin\n"
            f"{hashlib.sha256(b'{}').hexdigest()}  fp6/wfmt.json\n"
        )

        # Invalid flag combinations and unknown flags fail before touching partials.
        bad_combo = run([repo / "scripts/download.sh", "--resume", "--clean", "models/dsv4"], self.env)
        self.assertNotEqual(bad_combo.returncode, 0)
        self.assertIn("cannot combine --resume and --clean", bad_combo.stderr)

        bad_flag = run([repo / "scripts/download.sh", "--bogus", "models/dsv4"], self.env)
        self.assertNotEqual(bad_flag.returncode, 0)
        self.assertIn("unknown option", bad_flag.stderr)

        # `--resume` with 0 partials fails clearly.
        no_partial = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertNotEqual(no_partial.returncode, 0)
        self.assertIn("no partial download found", no_partial.stderr)

        # Early failure before any files are downloaded cleans up empty stage dir (incl. `.dsv4-revision`).
        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\nexit 1\n")
        (self.tmp / "bin/docker").chmod(0o755)
        early_fail = run([repo / "scripts/download.sh", "models/dsv4"], self.env)
        self.assertNotEqual(early_fail.returncode, 0)
        self.assertEqual(list((repo / "models").glob(".dsv4.partial.*")), [])

        # Simulate a partial download writing `weights.bin`, failing checksum before `fp6/`.
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            "    out=${a%:/tmp/out}\n"
            '    printf \'weights-data\' > "$out/weights.bin"\n'
            "  fi\n"
            "done\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        first = run([repo / "scripts/download.sh", "models/dsv4"], self.env)
        self.assertNotEqual(first.returncode, 0)
        partials = list((repo / "models").glob(".dsv4.partial.*"))
        self.assertEqual(len(partials), 1)
        stage_path = partials[0]
        self.assertTrue((stage_path / ".dsv4-revision").is_file())

        # `--resume` with missing `.dsv4-revision` fails with `--clean` guidance.
        rev_backup = (stage_path / ".dsv4-revision").read_text()
        (stage_path / ".dsv4-revision").unlink()
        missing_rev = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertNotEqual(missing_rev.returncode, 0)
        self.assertIn("--clean", missing_rev.stderr)

        # `--resume` with mismatched revision fails with `--clean` guidance.
        (stage_path / ".dsv4-revision").write_text("other/model@" + "b" * 40 + "\n")
        mismatch_rev = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertNotEqual(mismatch_rev.returncode, 0)
        self.assertIn("--clean", mismatch_rev.stderr)
        (stage_path / ".dsv4-revision").write_text(rev_backup)

        # `--resume` with >1 partials fails clearly.
        extra_stage = repo / "models/.dsv4.partial.EXTRA1"
        extra_stage.mkdir()
        multi = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertNotEqual(multi.returncode, 0)
        self.assertIn("multiple partial downloads", multi.stderr)
        shutil.rmtree(extra_stage)

        # `--resume` with matching revision reuses the single partial, adds `fp6/`, strips `.dsv4-revision`, and promotes.
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            "    out=${a%:/tmp/out}\n"
            '    [[ -f "$out/weights.bin" ]] || exit 2\n'
            '    mkdir -p "$out/fp6"\n'
            '    printf \'{}\' > "$out/fp6/wfmt.json"\n'
            "  fi\n"
            "done\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        resumed = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertTrue((repo / "models/dsv4/weights.bin").is_file())
        self.assertTrue((repo / "models/dsv4/fp6/wfmt.json").is_file())
        self.assertFalse((repo / "models/dsv4/.dsv4-revision").exists())
        self.assertEqual(list((repo / "models").glob(".dsv4.partial.*")), [])

        # `--clean` removes prior partials for that target dir and completes a fresh download.
        stale1 = repo / "models/.dsv4-clean.partial.STALE1"
        stale2 = repo / "models/.dsv4-clean.partial.STALE2"
        stale1.mkdir()
        stale2.mkdir()
        (stale1 / "junk.bin").write_text("stale")
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            "    out=${a%:/tmp/out}\n"
            '    printf \'weights-data\' > "$out/weights.bin"\n'
            '    mkdir -p "$out/fp6"\n'
            '    printf \'{}\' > "$out/fp6/wfmt.json"\n'
            "  fi\n"
            "done\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        cleaned = run([repo / "scripts/download.sh", "--clean", "models/dsv4-clean"], self.env)
        self.assertEqual(cleaned.returncode, 0, cleaned.stderr)
        self.assertFalse(stale1.exists())
        self.assertFalse(stale2.exists())
        self.assertTrue((repo / "models/dsv4-clean/fp6/wfmt.json").is_file())
        self.assertFalse((repo / "models/dsv4-clean/.dsv4-revision").exists())

    def test_download_failed_mv_preserves_revision_and_resume_skips_redownload(self):
        repo = self.download_repo("repo_mv_fail")
        (repo / "model.sha256").write_text(
            f"{hashlib.sha256(b'weights-data').hexdigest()}  weights.bin\n"
            f"{hashlib.sha256(b'{}').hexdigest()}  fp6/wfmt.json\n"
        )
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'echo "$*" >> "$FAKE_LOG"\n'
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            "    out=${a%:/tmp/out}\n"
            '    printf \'weights-data\' > "$out/weights.bin"\n'
            '    mkdir -p "$out/fp6"\n'
            '    printf \'{}\' > "$out/fp6/wfmt.json"\n'
            "  fi\n"
            "done\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)

        mv_stub = self.tmp / "bin/mv"
        mv_stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ ${1:-} == --version ]]; then exit 0; fi\n'
            'echo "mv $*" >> "$FAKE_LOG"\n'
            "exit 74\n"
        )
        mv_stub.chmod(0o755)

        first = run([repo / "scripts/download.sh", "models/dsv4"], self.env)
        self.assertEqual(first.returncode, 74, first.stderr)
        self.assertFalse((repo / "models/dsv4").exists())
        partials = list((repo / "models").glob(".dsv4.partial.*"))
        self.assertEqual(len(partials), 1)
        stage_path = partials[0]
        self.assertTrue((stage_path / "weights.bin").is_file())
        self.assertTrue((stage_path / "fp6/wfmt.json").is_file())
        self.assertTrue((stage_path / ".dsv4-revision").is_file())
        self.assertEqual(
            (stage_path / ".dsv4-revision").read_text(),
            f"org/model@{'a' * 40}\n",
        )
        self.assertIn("partial download kept in", first.stderr)
        self.assertTrue(any(c.startswith("mv ") for c in self.calls()))

        # Removing the failing mv and blocking docker proves --resume promotes the verified stage without re-downloading.
        mv_stub.unlink()
        self.log.unlink()
        (self.tmp / "bin/docker").write_text(
            '#!/usr/bin/env bash\necho "unexpected docker $*" >> "$FAKE_LOG"\nexit 99\n'
        )
        (self.tmp / "bin/docker").chmod(0o755)

        resumed = run([repo / "scripts/download.sh", "--resume", "models/dsv4"], self.env)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(self.calls(), [])
        self.assertTrue((repo / "models/dsv4/weights.bin").is_file())
        self.assertTrue((repo / "models/dsv4/fp6/wfmt.json").is_file())
        self.assertFalse((repo / "models/dsv4/.dsv4-revision").exists())
        self.assertEqual(list((repo / "models").glob(".dsv4.partial.*")), [])

        # Empty model.sha256 under --resume must still invoke docker instead of falsely treating the stage as verified.
        repo_empty = self.download_repo("repo_empty_manifest")
        (repo_empty / "model.sha256").write_text("")
        partial_empty = repo_empty / "models/.dsv4.partial.EMPTY1"
        partial_empty.mkdir(parents=True)
        (partial_empty / "part.bin").write_text("partial")
        (partial_empty / ".dsv4-revision").write_text(f"org/model@{'a' * 40}\n")
        (self.tmp / "bin/docker").write_text(
            '#!/usr/bin/env bash\necho "$*" >> "$FAKE_LOG"\nexit 99\n'
        )
        (self.tmp / "bin/docker").chmod(0o755)

        resumed_empty = run(
            [repo_empty / "scripts/download.sh", "--resume", "models/dsv4"], self.env
        )
        self.assertEqual(resumed_empty.returncode, 99, resumed_empty.stderr)
        self.assertTrue(any(c.startswith("run ") for c in self.calls()))

        # SIGTERM during mv triggers cleanup() trap directly and still restores .dsv4-revision.
        repo_sig = self.download_repo("repo_mv_sigterm")
        (repo_sig / "model.sha256").write_text(
            f"{hashlib.sha256(b'weights-data').hexdigest()}  weights.bin\n"
        )
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            '    printf \'weights-data\' > "${a%:/tmp/out}/weights.bin"\n'
            "  fi\n"
            "done\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        mv_stub.write_text(
            "#!/usr/bin/env bash\n"
            'if [[ ${1:-} == --version ]]; then exit 0; fi\n'
            "kill -TERM $PPID\n"
        )
        mv_stub.chmod(0o755)

        sig_run = run([repo_sig / "scripts/download.sh", "models/dsv4"], self.env)
        self.assertNotEqual(sig_run.returncode, 0)
        self.assertFalse((repo_sig / "models/dsv4").exists())
        sig_partials = list((repo_sig / "models").glob(".dsv4.partial.*"))
        self.assertEqual(len(sig_partials), 1)
        self.assertTrue((sig_partials[0] / ".dsv4-revision").is_file())
        self.assertEqual(
            (sig_partials[0] / ".dsv4-revision").read_text(),
            f"org/model@{'a' * 40}\n",
        )

    def make_run_repo(self, name="run_repo"):
        repo = self.tmp / name
        (repo / "scripts").mkdir(parents=True)
        (repo / "configs").mkdir()
        for f in ("run.sh", "peer_sync.py", "lib.sh"):
            shutil.copy2(SCRIPTS / f, repo / "scripts" / f)
        for f in ("tp1.env.example", "tp2.env.example"):
            shutil.copy2(ROOT / "configs" / f, repo / "configs" / f)
        (repo / "upstream.lock").write_text(
            "MODEL_REPO=org/model\nMODEL_REVISION=" + "a" * 40 + "\n"
        )
        (repo / "model.sha256").write_text(
            f"{hashlib.sha256(b'ok').hexdigest()}  weights.bin\n"
        )
        for stub in ("build.sh", "download.sh", "start.sh"):
            p = repo / "scripts" / stub
            p.write_text(
                "#!/usr/bin/env bash\n"
                f'echo "{stub} $*" >> "$FAKE_LOG"\n'
            )
            p.chmod(0o755)
        return repo

    def test_run_tp1_cold_and_warm_start(self):
        repo = self.make_run_repo("run_tp1")
        # Cold start: image missing (`docker image` exits 1) and models/dsv4-flash missing.
        res = run([repo / "scripts/run.sh", "tp1"], self.env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((repo / "tp1.env").is_file())
        calls = self.calls()
        self.assertTrue(any(c.startswith("build.sh dsv4-recipe:latest") for c in calls), calls)
        self.assertTrue(
            any(c.startswith(f"download.sh {repo / 'models/dsv4-flash'} dsv4-recipe:latest") for c in calls),
            calls,
        )
        self.assertTrue(any(c.startswith(f"start.sh {repo / 'tp1.env'}") for c in calls), calls)

        # Warm start: image exists and model dir exists; custom tp1.env is preserved.
        self.log.unlink()
        (repo / "models/dsv4-flash").mkdir(parents=True)
        with (repo / "tp1.env").open("a") as fh:
            fh.write("DSV4_FP6=off\n")
        (self.tmp / "bin/docker").write_text(
            "#!/usr/bin/env bash\n"
            'echo "$*" >> "$FAKE_LOG"\n'
            "exit 0\n"
        )
        (self.tmp / "bin/docker").chmod(0o755)
        warm = run([repo / "scripts/run.sh", "tp1"], self.env)
        self.assertEqual(warm.returncode, 0, warm.stderr)
        warm_calls = self.calls()
        self.assertFalse(any(c.startswith("build.sh ") for c in warm_calls), warm_calls)
        self.assertFalse(any(c.startswith("download.sh ") for c in warm_calls), warm_calls)
        self.assertTrue(any(c.startswith(f"start.sh {repo / 'tp1.env'}") for c in warm_calls), warm_calls)
        self.assertIn("DSV4_FP6=off\n", (repo / "tp1.env").read_text())

    def test_run_tp2_generates_env_overrides_and_validates(self):
        repo = self.make_run_repo("run_tp2")
        # Auto-detect mode: omits DSV4_ROCE_HCAS and DSV4_ROCE_GID_INDEX.
        res = run([repo / "scripts/run.sh", "tp2", "1", "127.0.0.1:29500"], self.env)
        self.assertEqual(res.returncode, 0, res.stderr)
        env_text = (repo / "tp2.env").read_text()
        self.assertIn("TP_RANK=1\n", env_text)
        self.assertIn("RENDEZVOUS=127.0.0.1:29500\n", env_text)
        self.assertNotIn("DSV4_ROCE_HCAS=", env_text)
        self.assertNotIn("DSV4_ROCE_GID_INDEX=", env_text)
        calls = self.calls()
        self.assertTrue(any(c.startswith("build.sh ") for c in calls), calls)
        self.assertTrue(any(c.startswith("download.sh ") for c in calls), calls)
        self.assertTrue(any(c.startswith(f"start.sh {repo / 'tp2.env'}") for c in calls), calls)

        # Explicit HCA list + GID index override, and reuse existing tp2.env via `run.sh tp2`.
        res2 = run(
            [repo / "scripts/run.sh", "tp2", "0", "127.0.0.1:29500", "mlx5_0,mlx5_1", "3"],
            self.env,
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        env_text2 = (repo / "tp2.env").read_text()
        self.assertIn("TP_RANK=0\n", env_text2)
        self.assertIn("DSV4_ROCE_HCAS=mlx5_0,mlx5_1\n", env_text2)
        self.assertIn("DSV4_ROCE_GID_INDEX=3\n", env_text2)

        self.log.unlink()
        (repo / "models/dsv4-flash").mkdir(parents=True)
        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\nexit 0\n")
        (self.tmp / "bin/docker").chmod(0o755)
        reused = run([repo / "scripts/run.sh", "tp2"], self.env)
        self.assertEqual(reused.returncode, 0, reused.stderr)
        self.assertEqual(self.calls(), [f"start.sh {repo / 'tp2.env'}"])

        # Invalid rank or unfilled placeholder fails before touching tp2.env or building/downloading.
        self.log.unlink()
        bad_rank = run([repo / "scripts/run.sh", "tp2", "2", "127.0.0.1:29500"], self.env)
        self.assertNotEqual(bad_rank.returncode, 0)
        bad_placeholder = run([repo / "scripts/run.sh", "tp2", "1", "<rank0-ip>:<port>"], self.env)
        self.assertNotEqual(bad_placeholder.returncode, 0)
        bad_mode = run([repo / "scripts/run.sh", "tp3"], self.env)
        self.assertNotEqual(bad_mode.returncode, 0)
        self.assertEqual(self.calls(), [])
        self.assertEqual((repo / "tp2.env").read_text(), env_text2)

    def test_download_from_peer_copies_verifies_and_falls_back(self):
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        payload = b"peer-weights-data"
        digest = hashlib.sha256(payload).hexdigest()
        rev = f"org/model@{'a' * 40}"
        state = {"status": "downloading", "rev": rev, "synced": False}

        class PeerHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/status":
                    if state["status"] == "downloading":
                        body = f"downloading {state['rev']}\n".encode()
                        state["status"] = "ready"
                    else:
                        body = f"ready {state['rev']}\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/files/weights.bin":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/synced":
                    state["synced"] = True
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                else:
                    self.send_error(404)

        srv = HTTPServer(("127.0.0.1", 0), PeerHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)

        repo = self.download_repo("repo_peer_ok")
        (repo / "model.sha256").write_text(f"{digest}  weights.bin\n")
        real_curl_bin = self.tmp / "bin_real_curl"
        real_curl_bin.mkdir()
        shutil.copy2(self.tmp / "bin/docker", real_curl_bin / "docker")
        env = {
            "PATH": f"{real_curl_bin}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "DSV4_PEER_POLL_SEC": "0.05",
        }
        res = run(
            [repo / "scripts/download.sh", "--from-peer", f"http://127.0.0.1:{port}", "models/dsv4"],
            env,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((repo / "models/dsv4/weights.bin").read_bytes(), payload)
        self.assertTrue(state["synced"])
        self.assertFalse(any(c.startswith("run ") for c in self.calls()), self.calls())

        # Revision mismatch falls back to Hugging Face (`docker run`).
        state["rev"] = f"org/model@{'b' * 40}"
        self.log.unlink(missing_ok=True)
        repo_mismatch = self.download_repo("repo_peer_mismatch")
        (repo_mismatch / "model.sha256").write_text(f"{digest}  weights.bin\n")
        (real_curl_bin / "docker").write_text(
            "#!/usr/bin/env bash\n"
            'echo "$*" >> "$FAKE_LOG"\n'
            'for a in "$@"; do\n'
            "  if [[ $a == *:/tmp/out ]]; then\n"
            '    printf %s "peer-weights-data" > "${a%:/tmp/out}/weights.bin"\n'
            "  fi\n"
            "done\n"
        )
        (real_curl_bin / "docker").chmod(0o755)
        res_mm = run(
            [repo_mismatch / "scripts/download.sh", "--from-peer", f"http://127.0.0.1:{port}", "models/dsv4"],
            env,
        )
        self.assertEqual(res_mm.returncode, 0, res_mm.stderr)
        self.assertTrue(any(c.startswith("run ") for c in self.calls()), self.calls())

        # Unreachable peer port also falls back cleanly to Hugging Face.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        self.log.unlink(missing_ok=True)
        repo_closed = self.download_repo("repo_peer_closed")
        (repo_closed / "model.sha256").write_text(f"{digest}  weights.bin\n")
        res_cl = run(
            [repo_closed / "scripts/download.sh", "--from-peer", f"http://127.0.0.1:{closed_port}", "models/dsv4"],
            {**env, "DSV4_PEER_CONNECT_RETRIES": "1"},
        )
        self.assertEqual(res_cl.returncode, 0, res_cl.stderr)
        self.assertTrue(any(c.startswith("run ") for c in self.calls()), self.calls())

    def test_run_tp2_peer_sync_server_allowlist_and_rank1_flag(self):
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            rv_port = s.getsockname()[1]
        sync_port = rv_port + 2

        # Rank 0 starts ephemeral read-only weight server for model.sha256 entries only,
        # rejects traversal/unlisted files, and cleans up the server when run.sh exits.
        repo0 = self.make_run_repo("run_tp2_rank0")
        (repo0 / "upstream.lock").write_text(
            "MODEL_REPO=org/model\nMODEL_REVISION=" + "a" * 40 + "\n"
        )
        (repo0 / "model.sha256").write_text(
            f"{hashlib.sha256(b'ok').hexdigest()}  weights.bin\n"
        )
        model_dir = repo0 / "models/dsv4-flash"
        model_dir.mkdir(parents=True)
        (model_dir / "weights.bin").write_bytes(b"ok")
        (model_dir / "unlisted.txt").write_text("secret")
        (repo0 / "scripts/start.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'echo "start.sh $*" >> "$FAKE_LOG"\n'
            f'url="http://127.0.0.1:{sync_port}"\n'
            'python3 - "$url" <<\'PY\'\n'
            "import sys, urllib.error, urllib.request\n"
            "u = sys.argv[1]\n"
            "assert urllib.request.urlopen(u + '/status').read().decode().startswith('ready ')\n"
            "assert urllib.request.urlopen(u + '/files/weights.bin').read() == b'ok'\n"
            "for bad in ('/files/unlisted.txt', '/files/../secret.txt'):\n"
            "    try:\n"
            "        urllib.request.urlopen(u + bad)\n"
            "        raise AssertionError(f'expected 404 for {bad}')\n"
            "    except urllib.error.HTTPError as e:\n"
            "        assert e.code == 404, (bad, e.code)\n"
            "PY\n"
        )
        (repo0 / "scripts/start.sh").chmod(0o755)
        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\nexit 0\n")
        (self.tmp / "bin/docker").chmod(0o755)
        res0 = run(
            [repo0 / "scripts/run.sh", "tp2", "0", f"127.0.0.1:{rv_port}"],
            {**self.env, "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}"},
        )
        self.assertEqual(res0.returncode, 0, res0.stderr)

        # Verify ephemeral server exited cleanly with run.sh (SO_REUSEADDR ignores TIME_WAIT).
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", sync_port))

        # Rank 0 cold start (models/dsv4-flash initially absent) downloads weights and exits cleanly.
        repo0_cold = self.make_run_repo("run_tp2_rank0_cold")
        (repo0_cold / "scripts/download.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'mkdir -p "$1"\n'
            'printf ok > "$1/weights.bin"\n'
        )
        (repo0_cold / "scripts/download.sh").chmod(0o755)
        res0_cold = run(
            [repo0_cold / "scripts/run.sh", "tp2", "0", f"127.0.0.1:{rv_port}"],
            {**self.env, "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}"},
        )
        self.assertEqual(res0_cold.returncode, 0, res0_cold.stderr)
        self.assertEqual((repo0_cold / "models/dsv4-flash/weights.bin").read_bytes(), b"ok")

        # Rank 1 passes `--from-peer http://127.0.0.1:<rv_port+2>` to download.sh.
        self.log.unlink()
        repo1 = self.make_run_repo("run_tp2_rank1")
        res1 = run(
            [repo1 / "scripts/run.sh", "tp2", "1", f"127.0.0.1:{rv_port}"],
            self.env,
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        calls1 = self.calls()
        self.assertTrue(
            any(
                c.startswith(
                    f"download.sh --from-peer http://127.0.0.1:{sync_port} {repo1 / 'models/dsv4-flash'} "
                )
                for c in calls1
            ),
            calls1,
        )

    def test_download_mounts_host_hf_token_when_env_unset(self):
        repo = self.download_repo("repo_tok")
        (self.tmp / "bin/docker").write_text('#!/usr/bin/env bash\necho "$*" >> "$FAKE_LOG"\nexit 1\n')
        (self.tmp / "bin/docker").chmod(0o755)
        token_file = self.tmp / "hf_token"
        token_file.write_text("hf_test_token_value\n")

        # When HF_TOKEN is unset/empty, mount host token read-only at /tmp/hf/token.
        res_file = run(
            [repo / "scripts/download.sh", "models/dsv4"],
            {**self.env, "HF_TOKEN": "", "HF_TOKEN_PATH": str(token_file)},
        )
        self.assertNotEqual(res_file.returncode, 0)
        call_file = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn(f"-v {token_file}:/tmp/hf/token:ro", call_file)
        self.assertNotIn("-e HF_TOKEN", call_file)

        # When HF_TOKEN is set, -e HF_TOKEN takes precedence and token file is not mounted.
        self.log.unlink()
        res_env = run(
            [repo / "scripts/download.sh", "models/dsv4"],
            {**self.env, "HF_TOKEN": "tok-override", "HF_TOKEN_PATH": str(token_file)},
        )
        self.assertNotEqual(res_env.returncode, 0)
        call_env = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn("-e HF_TOKEN", call_env)
        self.assertNotIn("/tmp/hf/token:ro", call_env)

    def test_start_mounts_cpu_dma_latency_when_present(self):
        env_file = self.filled("tp1.env.example")
        res_present = run(
            [SCRIPTS / "start.sh", env_file],
            {**self.env, "INFINIBAND_DEV": str(self.tmp / "no_ib"), "CPU_DMA_LATENCY_DEV": "/dev/null"},
        )
        self.assertEqual(res_present.returncode, 0, res_present.stderr)
        run_line = next(c for c in self.calls() if c.startswith("run "))
        self.assertIn("--device /dev/null:/dev/cpu_dma_latency", run_line)

        self.log.unlink()
        (self.tmp / "log.up").unlink(missing_ok=True)
        res_absent = run(
            [SCRIPTS / "start.sh", env_file],
            {**self.env, "INFINIBAND_DEV": str(self.tmp / "no_ib"), "CPU_DMA_LATENCY_DEV": str(self.tmp / "no_dma")},
        )
        self.assertEqual(res_absent.returncode, 0, res_absent.stderr)
        run_line2 = next(c for c in self.calls() if c.startswith("run "))
        self.assertNotIn("/dev/cpu_dma_latency", run_line2)

    def test_run_tp2_preserves_existing_env_settings(self):
        repo = self.make_run_repo("run_tp2_preserve")
        (repo / "models/custom").mkdir(parents=True)
        (self.tmp / "bin/docker").write_text("#!/usr/bin/env bash\nexit 0\n")
        (self.tmp / "bin/docker").chmod(0o755)
        (repo / "tp2.env").write_text(
            "IMAGE=dsv4-recipe:latest\n"
            "MODEL_DIR=models/custom\n"
            "CACHE_DIR=cache\n"
            "DSV4_HOST=127.0.0.1\n"
            "DSV4_PORT=8000\n"
            "SERVED_MODEL_NAME=deepseek-v4-flash\n"
            "MAX_MODEL_LEN=65536\n"
            "DSV4_FP6=off\n"
            "TP_SIZE=2\n"
            "TP_RANK=0\n"
            "NNODES=2\n"
            "RENDEZVOUS=127.0.0.1:29500\n"
            "DSV4_ROCE_HCAS=mlx5_0\n"
        )
        res = run([repo / "scripts/run.sh", "tp2", "1", "127.0.0.1:29502"], self.env)
        self.assertEqual(res.returncode, 0, res.stderr)
        updated = (repo / "tp2.env").read_text()
        self.assertIn("MODEL_DIR=models/custom\n", updated)
        self.assertIn("MAX_MODEL_LEN=65536\n", updated)
        self.assertIn("DSV4_FP6=off\n", updated)
        self.assertIn("DSV4_ROCE_HCAS=mlx5_0\n", updated)
        self.assertIn("TP_RANK=1\n", updated)
        self.assertIn("RENDEZVOUS=127.0.0.1:29502\n", updated)

        # Explicit RoCE args update/append while keeping other custom settings.
        res2 = run(
            [repo / "scripts/run.sh", "tp2", "0", "127.0.0.1:29504", "mlx5_0,mlx5_1", "3"],
            self.env,
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        updated2 = (repo / "tp2.env").read_text()
        self.assertIn("DSV4_FP6=off\n", updated2)
        self.assertIn("DSV4_ROCE_HCAS=mlx5_0,mlx5_1\n", updated2)
        self.assertIn("DSV4_ROCE_GID_INDEX=3\n", updated2)

    def test_download_from_peer_retries_initial_connect(self):
        import socket
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, HTTPServer

        payload = b"retry-peer-data"
        digest = hashlib.sha256(payload).hexdigest()
        rev = f"org/model@{'a' * 40}"

        class RetryHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/status":
                    body = f"ready {rev}\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/files/weights.bin":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_error(404)

            def do_POST(self):
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        def delayed_start():
            time.sleep(0.15)
            srv = HTTPServer(("127.0.0.1", port), RetryHandler)
            self.addCleanup(srv.shutdown)
            self.addCleanup(srv.server_close)
            srv.serve_forever()

        threading.Thread(target=delayed_start, daemon=True).start()
        repo = self.download_repo("repo_peer_retry")
        (repo / "model.sha256").write_text(f"{digest}  weights.bin\n")
        real_curl_bin = self.tmp / "bin_retry_curl"
        real_curl_bin.mkdir()
        shutil.copy2(self.tmp / "bin/docker", real_curl_bin / "docker")
        env = {
            "PATH": f"{real_curl_bin}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LOG": str(self.log),
            "DSV4_PEER_POLL_SEC": "0.05",
            "DSV4_PEER_CONNECT_RETRIES": "10",
        }
        res = run(
            [repo / "scripts/download.sh", "--from-peer", f"http://127.0.0.1:{port}", "models/dsv4"],
            env,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((repo / "models/dsv4/weights.bin").read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
