# dsv4-recipe Reference

Detailed API, configuration, benchmark, access/build, layout, and verification
reference for [`README.md`](../README.md).

## Supported OpenAI API

`dsv4-serve` exposes the following HTTP endpoints:

- `GET /v1/models` — returns `SERVED_MODEL_NAME` (`deepseek-v4-flash`) and `max_model_len`.
- `POST /v1/chat/completions` — OpenAI chat completions (streaming SSE and non-streaming JSON), DeepSeek V4 thinking mode (`enable_thinking` / `reasoning_effort` and `chat_template_kwargs`), DSML `tools` (`tool_choice` omitted/`null`/`"auto"`/`"none"`, where `"none"` disables structured `tool_calls` output parsing while preserving prompts), `temperature` (defaulting to `1.0`), `seed`, `max_tokens` / `max_completion_tokens`, `min_tokens` / `min_new_tokens`, `ignore_eos`, `logprobs` / `top_logprobs` (up to `64`), `prompt_logprobs` (returned on non-streaming JSON responses only), `cache_salt` / `cache_prompt`, `stream_options` (`include_usage`, `continuous_usage_stats`), and `return_token_ids` / `return_tokens_as_token_ids`.
- `POST /v1/completions` — non-streaming JSON text or token-ID completions (`prompt` as string or `[u32]`, `temperature` defaulting to `0.0`, `min_tokens` / `min_new_tokens`, `max_tokens`, `seed`, `ignore_eos`, `logprobs`, `prompt_logprobs` returned on the non-streaming JSON response, `cache_salt`, and `return_token_ids` / `return_tokens_as_token_ids`).
- `POST /tokenize` — tokenizes chat `messages` (supporting `add_generation_prompt`, `tools`, `enable_thinking`, `reasoning_effort`, and `chat_template_kwargs`) or raw `prompt` (supporting `add_special_tokens`).
- `GET /health`, `GET /version`, `GET /metrics` — readiness, server version, and Prometheus `vllm:*` metrics.

**Unsupported / rejected options:**

- Requests to `/v1/chat/completions`, `/v1/completions`, or `/tokenize` specifying a mismatched `model` ID (anything other than `SERVED_MODEL_NAME`) are rejected with HTTP `404` (non-string `model` on `/tokenize` returns HTTP `400`).
- On both `/v1/chat/completions` and `/v1/completions`, non-no-op values for unsupported options are rejected with HTTP `400`:
  - `top_p` (only omitted/`null`/`1.0` accepted)
  - `stop` (only omitted/`null`/`""`/`[]` accepted)
  - `n` (only omitted/`null`/`1` accepted)
  - `frequency_penalty` and `presence_penalty` (only omitted/`null`/`0`/`0.0` no-ops accepted)
  - `logit_bias` (only omitted/`null`/`{}` no-ops accepted)
  - `response_format` (only omitted/`null` or `{"type": "text"}` accepted)
  - `tool_choice` (only omitted/`null`, `"auto"`, or `"none"` accepted; forced choices such as `"required"` or named function objects are rejected, and on `/v1/completions` `"auto"`/`"none"` are accepted as no-ops)
- `/v1/completions` rejects `stream: true` with HTTP `400`.
- `prompt_logprobs` is returned on non-streaming JSON responses only (not emitted in `/v1/chat/completions` SSE streams).

## Options (`DSV4_*` and env files)

[`scripts/entrypoint.sh`](../scripts/entrypoint.sh) translates container
environment variables into `dsv4-serve` CLI flags (and forwards any extra
arguments):

| Variable | Default | Purpose |
|---|---|---|
| `DSV4_HOST` / `DSV4_PORT` | `127.0.0.1` / `8000` | HTTP bind host and port on rank 0 |
| `SERVED_MODEL_NAME` | `deepseek-v4-flash` | Model ID reported by `/v1/models` |
| `MAX_MODEL_LEN` | `32768` (TP=1) / `262144` (TP=2) | Maximum context length |
| `MAX_NUM_SEQS` | `8` | Maximum concurrent sequences |
| `DSV4_MAX_VERIFY_ROWS` | `24` | Max packed speculative verify rows per step |
| `DSV4_FP6` | `on` | Auto-pass `--wfmt <effective-model-dir>/fp6/wfmt.json` resolved from `--model-dir`/`--model` (or `MODEL_PATH`/`DSV4_MODEL_DIR`), warning to stderr if enabled without a manifest (`off`/`0`/`false` disables) |
| `DSV4_ONLINE_E2M3` | `1` | Online FP6/E2M1/E2M2 dense weight conversion (`0` disables) |
| `DSV4_UNION_TOP5` | `on` | Target MoE routed-expert union pruning on short verify steps (`0`/`off`/`false`/`no` disables) |
| `DSV4_DRAFTER_UNION_MODE` | `1` | Drafter MoE routed-expert union pruning (`0` disables) |
| `DSV4_PM_QOS_US` | `20` | `/dev/cpu_dma_latency` target in microseconds (`<0` or `off` disables) |
| `DSV4_SWA_PAGE_CACHE_MB` | `256` | Prefix-cached SWA page cache budget in MiB |
| `DSV4_LOADER_O_DIRECT` | `1` | Use `O_DIRECT` streaming weight loader (`0` disables) |
| `DSV4_EXL3_PDL` | `1` | Programmatic Dependent Launch for CUDA kernels (`0` disables) |
| `DSV4_DRAFT_TOKENS` | `7..=8` (clamped) | Speculative draft block width (`1..=10`; clamped from checkpoint `dspark_block_size` to `7..=8` when unset) |
| `DSV4_VERIFY_CAP` | — | Fixed verify cap override (`0..=K`) |
| `DSV4_ROCE_HCAS` / `DSV4_ROCE_GID_INDEX` | auto | RoCE HCA device list and GID index for TP=2 |
| `START_TIMEOUT` | `3600` | Host env var for `scripts/start.sh` `/health` wait timeout (seconds) |

Fast output-changing optimizations (`DSV4_FP6=on`, `DSV4_ONLINE_E2M3=1`,
`DSV4_UNION_TOP5=on`, `DSV4_DRAFTER_UNION_MODE=1`) are enabled by default. To
disable these four defaults, edit the env file passed to
[`scripts/start.sh`](../scripts/start.sh) (replacing the default `DSV4_FP6=on`
line and adding the remaining three; on TP=2, apply to the env file on both
hosts):

```dotenv
DSV4_UNION_TOP5=0
DSV4_DRAFTER_UNION_MODE=0
DSV4_FP6=off
DSV4_ONLINE_E2M3=0
```

Shell-prefixed variables (such as `DSV4_FP6=off scripts/start.sh ...`) are not
forwarded into Docker by [`scripts/start.sh`](../scripts/start.sh) (which
passes `--env-file`), and an explicit CLI `--wfmt` argument or `DSV4_WFMT` value
overrides `DSV4_FP6=off`.

Even with those four switches disabled, independent boot-time conversion and
fallback controls remain active by default unless also disabled or overridden:
`DSV4_TARGET_FP8_HEAD` (quantizes `head.weight` to FP8 block-128; `0`/`false`/`off`
keeps BF16), `DSV4_FP8_MHC` (quantizes mHC `hc_*_fn` weights to FP8 E4M3; `0`
falls back to `DSV4_BF16_MHC`, which is also enabled by default to convert `hc_*_fn`
to BF16 unless `DSV4_BF16_MHC=0` keeps F32), and `DSV4_FP8_COMP` (quantizes TP=2
split compressor projections to FP8 block-128; `0` keeps BF16). In addition,
loader/mHC fallback paths (including `Fp8Block128` loading when `wfmt` is
disabled), drafter/later-layer format selectors (`DSV4_DRAFTER_HEAD_FMT`,
`DSV4_DRAFTER_BODY_FMT`, `DSV4_E2M2_START_LAYER`, `DSV4_E2M1_START_LAYER`; the
drafter format selectors are forced to `0` when `DSV4_ONLINE_E2M3=0`), and
`DSV4_MARKOV_INT4` (`0`/unset still boot-quantizes the Stage-B Markov head to
FP8 E4M3FN; `1` uses INT4) affect loaded precision. Exact output equivalence
with the base weights is unmeasured and not guaranteed.

Note: the `dsv4-serve` CLI flag `--lossy-per-req-verify-cap` (alias
`--per-req-verify-cap`) is retained as a compatibility no-op; the current
production scheduler always applies per-request verification caps directly.

## Benchmarks

`bench/` evaluates a running server through its OpenAI API (thinking off,
temperature 0) and reads `vllm:*` counters from `/metrics`. Run the clients
on the host (Python 3.11 to 3.13) with the downloaded tokenizer files:

```sh
scripts/bench-setup.sh                # pinned llama-benchy, aiperf, and scipy in .bench-venv/
python3 -m bench headline
```

| Part | Context requirement | What it measures |
|---|---|---|
| `headline` | `32768` (TP=1) | Single-stream `tg128@pp2048` decode tok/s and TTFT (3 runs) |
| `depth` | `0..16K` at `32768`; `32K` needs `>= 35008` | `tg128@pp2048` across `0`, `4096`, `16384`, `32768` context |
| `conc` | `32768` (TP=1) | `1`, `2`, `4`, `8` concurrent streams at depth 0 |
| `suite` | `32768` (TP=1) | Code, math, prose, extraction, summarize, RAG ([Spec-Bench](https://github.com/hemingkx/Spec-Bench)), and `mtp9` |
| `purrformance` | `32768` (TP=1) | Fixed prompt, no token limit, 3 warm-ups + 20 cold runs (60 s cap) |
| `agentx` | `>= 256000` (TP=2 `262144`) | SemiAnalysis AgentX traces via NVIDIA `aiperf` at 1, 2, 4 agents |

`headline`, `conc`, `suite`, and `purrformance` run at TP=1 `MAX_MODEL_LEN=32768`.
`python3 -m bench standard` runs `depth`, `conc`, and `suite`; its `depth=32768`
point (`32768 + 2048 + 128 + 64 = 35008` tokens) requires `MAX_MODEL_LEN >= 35008`
(or TP=2 `262144`), and `agentx` requires `262144`. Results are written to
`bench-runs/<time>-<id>/summary.json`. See `python3 -m bench --help`.

## Access, Build Prerequisites, and Verification Status

- **Checkpoint access:** [`upstream.lock`](../upstream.lock) pins the Hugging Face
  model repository
  `uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6` at
  revision `7b38e1c76cdf2554be4bcf8d7b68c53da7bc3965`, whose required files are
  checked against [`model.sha256`](../model.sha256). `HF_TOKEN` is optional for
  public repositories; [`scripts/download.sh`](../scripts/download.sh) runs
  inside the container with `HOME=/tmp` and `HF_HOME=/tmp/hf` isolated, forwards
  `HF_TOKEN` when set, and otherwise mounts a readable host CLI login token
  file (`HF_TOKEN_PATH`, `$HF_HOME/token`, `$XDG_CACHE_HOME/huggingface/token`,
  or `~/.cache/huggingface/token`) read-only at `/tmp/hf/token:ro` (needed only
  if the checkpoint is private/gated or for higher rate limits).
- **Image-build prerequisites:** [`scripts/build.sh`](../scripts/build.sh) invokes
  Docker BuildKit (`DOCKER_BUILDKIT=1`) on [`Dockerfile`](../Dockerfile) with
  the digest-pinned `nvidia/cuda:13.0.2-devel-ubuntu24.04` and
  `nvidia/cuda:13.0.2-runtime-ubuntu24.04` base images from
  [`upstream.lock`](../upstream.lock) and `DSV4_CUDA_ARCH=sm_121a`. Building the
  image requires outbound HTTPS access to Docker Hub, Ubuntu `apt`
  repositories (`build-essential`, `libibverbs-dev`, `libibverbs1`,
  `ibverbs-providers`, `python3`, `python3-pip`, `curl`, `pkg-config`,
  `ca-certificates`), `https://sh.rustup.rs` (installing Rust `stable`),
  `crates.io` (`cargo build --release --locked` against `Cargo.lock`), and PyPI
  (`huggingface-hub==0.34.4`). Because [`scripts/build.sh`](../scripts/build.sh)
  does not pass `--platform`, build on the target `linux/arm64` host (or
  configure BuildKit explicitly).
- **Hardware-evidence limits:** Live execution on NVIDIA DGX Spark (`GB10`),
  CUDA kernel parity, end-to-end `dsv4-serve` generation, and TP=2 RoCE
  multi-node inference have **not yet been verified on the current source
  tree**. CPU tests with `CUDA_VISIBLE_DEVICES=""` pass locally (skipping CUDA
  device assertions when no GPU is present), along with Python unit tests and
  ShellCheck, while live GPU and RoCE verification on the current tree remain
  pending. This repository also has no hosted CI workflows.
- **Baseline figures and configured limits:** No current-tree TP=1 or TP=2
  throughput, latency, memory, or tuning numbers are established for this
  tree; any prior throughput, latency, memory, or tuning figures referenced for
  DGX Spark runs are **prior baseline observations** from earlier builds rather
  than current-tree measurements. In addition, the `MAX_MODEL_LEN` defaults in
  [`configs/tp1.env.example`](../configs/tp1.env.example) (`32768`) and
  [`configs/tp2.env.example`](../configs/tp2.env.example) (`262144`) are
  **configuration bounds** passed to `dsv4-serve`, not measured full-context
  capacity on live hardware.
- **Trust boundary & container defaults:** `dsv4-serve` provides no built-in
  TLS or client authentication on its HTTP API (which defaults to `127.0.0.1:8000`
  loopback), and the TP=2 TCP control rendezvous (`RENDEZVOUS` port) and RoCE
  bootstrap channel (`port + 1`) are unauthenticated and unencrypted (wire
  frames carry token IDs). When using [`scripts/run.sh`](../scripts/run.sh) on
  TP=2, rank 0 also runs an ephemeral unauthenticated read-only HTTP server on
  `<rank0-ip>:<port+2>` (serving only [`model.sha256`](../model.sha256)
  entries until serving is ready) so rank 1 can copy verified weights without a
  second Hugging Face download. Run each deployment on a dedicated, isolated
  peer network for **one trust group per deployment**; do not expose HTTP,
  rendezvous, weight-sync, or RoCE ports to untrusted networks or share a
  deployment across untrusted tenants without an external authenticating proxy
  and tenant isolation. For both TP=1 and TP=2 deployments,
  [`scripts/start.sh`](../scripts/start.sh) launches the container with
  `--network host --ipc host`, `--gpus all`, `/dev/infiniband` and
  `/dev/cpu_dma_latency` device access (when present), and a read-only weights
  mount (`/models/dsv4:ro`). Because
  [`scripts/start.sh`](../scripts/start.sh) does not pass `--user` to
  `docker run` and [`Dockerfile`](../Dockerfile) leaves `USER` unset, the
  serving container runs as `root` (UID 0) by default (unlike
  [`scripts/download.sh`](../scripts/download.sh), which passes
  `--user "$(id -u):$(id -g)"`). Additionally, `CACHE_DIR` (`cache/` by
  default) is mounted read-write as `/cache/huggingface` inside the serving
  container and is also shared by `bench/`, which stores downloaded benchmark
  datasets and caches under `cache/bench/` by default; configure `CACHE_DIR`
  separately if you do not want benchmark caches inside the serving container's
  mount.

## Repository Layout

| Path | Purpose |
|---|---|
| `crates/dsv4-core/` | Engine config, errors, execution plan, tensor descriptors, `vllm:*` Prometheus metrics |
| `crates/dsv4-cuda/` | CUDA runtime/stream/event/graph wrappers, Green Contexts, PM QoS guard |
| `crates/dsv4-loader/` | `O_DIRECT` loader, SafeTensors & `.npy`/`.npz` parsers, EXL3/WFMT/FP8 weight loaders, V4 tokenizer |
| `crates/dsv4-exl3/` | EXL3 MoE (`mcg`/`mul1`), FP6 `wfmt` dense GEMM, router, mHC/Sinkhorn-Knopp, and RMSNorm CUDA kernels |
| `crates/dsv4-attn/` | Sparse MLA, SWA KV/RoPE, YaRN, and compressor/indexer CUDA kernels |
| `crates/dsv4-comm/` | RoCEv2 GPUDirect RDMA host proxy, device collectives, and Markov walk kernels |
| `crates/dsv4-model/` | KV/SWA page caches, arena, drafter, ConfGate, scheduler, pipeline, and live runtime |
| `crates/dsv4-server/` | `dsv4-serve` binary (`axum` OpenAI HTTP API + `/health`, `/metrics`, `/tokenize`) |
| `configs/` | `tp1.env.example` and `tp2.env.example` templates |
| `docs/` | Detailed API, configuration, benchmark, and repository reference ([`reference.md`](reference.md)) |
| `scripts/` | `run.sh`, `peer_sync.py`, `build.sh`, `download.sh`, `entrypoint.sh`, `start.sh`, `stop.sh`, `bench-setup.sh`, `lib.sh` |
| `bench/` | OpenAI API benchmark harness (`python3 -m bench`) |
| `tests/` | Host CPU unit tests (`unittest`) |
| `third_party/LICENSES/` | Third-party license texts shipped in the image |

## Checks

```sh
cargo check --workspace --all-targets --locked
cargo test --workspace --locked
python3 -m unittest discover -s tests -v
find scripts -name '*.sh' -print0 | xargs -0 shellcheck -x
```

All CUDA workspace checks run inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`
with `libibverbs-dev` and `/usr/local/cuda/lib64/stubs/libcuda.so.1`; GPU tests
skip gracefully when no CUDA device is attached. `dsv4-core` and `dsv4-loader`
also test natively on CPU/macOS.

## Weights and Attribution

This repository is licensed under the Apache License, Version 2.0. See
[`LICENSE`](../LICENSE), [`NOTICE`](../NOTICE),
[`THIRD_PARTY.md`](../THIRD_PARTY.md), and
[`third_party/LICENSES/`](../third_party/LICENSES/).

- **Weights:** [`uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6`](https://huggingface.co/uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6)
  is based on `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT;
  [`third_party/LICENSES/deepseek-MIT.txt`](../third_party/LICENSES/deepseek-MIT.txt)),
  with intermediate 2-bit EXL3 routed-expert quantization attributed to
  `wrldsuksgo2mars` / T.J. Purtell
  (`DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1`), whose original model card,
  license grant, and calibration corpus details cannot be independently verified
  from public sources. Uncharted Intelligence supplies the FP6 (`e2m3rel32`)
  dense overlay (`fp6/`). `dspark_conf_feat_head.npz` is excluded from the
  18-entry [`model.sha256`](../model.sha256) manifest and is optionally loaded
  locally by `dsv4-loader` when present in the model directory
  ([`scripts/download.sh`](../scripts/download.sh) fetches the full pinned
  Hugging Face snapshot and verifies the 18 files listed in `model.sha256`).
- **Shipped benchmark prompt:** [`bench/data/purrformance.txt`](../bench/data/purrformance.txt)
  (Apache-2.0, Copyright (c) 2026 Uncharted Intelligence; authored in-house with
  no external source).
