# AGENTS.md

How to work in this repo. Usage is in [README.md](README.md).

## Commands

```sh
cargo check --workspace --all-targets --locked                # workspace check (Linux + CUDA + libibverbs-dev)
cargo test --workspace --locked                               # Rust + CUDA tests (GPU tests skip if no device)
python3 -m unittest discover -s tests -v                      # Python unit tests (CPU only, stdlib only)
find scripts -name '*.sh' -print0 | xargs -0 shellcheck -x    # shell lint
scripts/build.sh                                              # container image (Docker BuildKit, arm64)
scripts/start.sh <env-file> / scripts/stop.sh                 # serve (DGX Spark)
```

Before a change is done, `cargo check`, `cargo test`, `unittest`, and
`shellcheck` must pass.
A change that affects serving should also be built and verified on a DGX Spark:
`/health` answers and `/v1/chat/completions` returns tokens.

## Layout rules

- Workspace crates live in `crates/dsv4-{core,cuda,loader,exl3,attn,comm,model,server}`.
  The server binary is `dsv4-serve`.
- This engine supports DeepSeek V4 Flash only.
- All engine and build environment variables use the `DSV4_` prefix.
- Keep `vllm:*` Prometheus `/metrics` names exact for `bench/` compatibility.
- Keep weights (`models/`), runtime caches (`cache/`), and benchmark outputs
  (`bench-runs/`) inside the repo directory (all gitignored). Relative paths in
  configs and scripts resolve against the repo root.
- Python tests live in `tests/test_<name>.py`, use stdlib `unittest`, and run on
  CPU only. Rust GPU tests must check `dsv4_cuda::device_count().unwrap_or(0) <= 0`
  and skip cleanly when no CUDA device is present.
- `third_party/LICENSES/` holds third-party license texts shipped into the image.

## Never

- Commit weights, secrets, machine addresses, hostnames, user names, or home
  paths. Use `<placeholder>` values (only `127.0.0.1` and `0.0.0.0` are allowed
  as loopback/bind literals).
- Add dependencies (Cargo, pip, apt, container image, GitHub Action) without the
  maintainer's OK.
- Modify `bench/` tolerances or harness contracts when optimizing the engine.

## Pull requests

- One topic per PR, on a branch `<category>/<topic>` (`feat/`, `perf/`, `fix/`,
  `build/`, `ci/`, `test/`, `docs/`, `chore/`). Open it as a draft.
- New code files under `crates/` (`.rs`, `.cu`, `.cuh`, `.c`, `.h`),
  `scripts/*.sh`, and `bench/*.py` start with `SPDX-License-Identifier: Apache-2.0`
  and `Copyright (c) 2026 Uncharted Intelligence`.
- Do NOT add SPDX/copyright headers to `tests/*.py` or non-code files
  (`Dockerfile`, `.dockerignore`, `.gitignore`, `Cargo.toml`, `Cargo.lock`,
  `configs/*.env.example`, `upstream.lock`, `model.sha256`,
  `*.md`, `*.txt`).
- Keep code, commits, and PR text short and plain. Only maintainers merge.
