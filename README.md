# dsv4-recipe

Serve DeepSeek V4 Flash on one or two NVIDIA DGX Spark (GB10, `sm_121a`) hosts
with `dsv4-serve`, a native Rust + CUDA inference server.

Pinned base images and checkpoint revisions are in [`upstream.lock`](upstream.lock).
Full API, configuration, benchmark, and verification details are in
[`docs/reference.md`](docs/reference.md).

Read [how we built and benchmarked the Rust and CUDA engine for DeepSeek V4 Flash on DGX Spark](https://www.unchartedintelligence.ai/blog/deepseek-v4-flash-on-dgx-spark).

## Requirements

- DGX Spark (GB10), Docker with BuildKit and NVIDIA container runtime
- ~85 GB free disk for quantized weights and FP6 overlay
- Two Sparks only: active RoCEv2 link (`/dev/infiniband`) between hosts
- Python >= 3.11 for tests (`3.11`–`3.13` for `bench/`)

## Quick start (one Spark)

```sh
scripts/run.sh tp1
```

Creates `tp1.env`, builds `dsv4-recipe:latest` and downloads weights into
`models/dsv4-flash` if missing, then starts serving on `http://127.0.0.1:8000/v1`.
Test the API:

```sh
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

Stop with `scripts/stop.sh`. Resume an interrupted download with
`scripts/download.sh --resume` (or `scripts/download.sh --clean`).

## Two Sparks (TP=2)

On Spark 0 (head, rank 0):

```sh
scripts/run.sh tp2 0 <rank0-ip>:29500
```

Then on Spark 1 (worker, rank 1):

```sh
scripts/run.sh tp2 1 <rank0-ip>:29500
```

- **Address & ports:** Uses three consecutive ports (`port`, `port+1`, `port+2`,
  so `port <= 65533`). Use `<rank0-ip>` on the direct inter-Spark link when
  available (any reachable IP works, but the direct link is much faster for the
  ~85 GB zero-SSH weight sync).
- **Zero-SSH weight sync:** Rank 0 serves verified `model.sha256` files
  read-only on `<rank0-ip>:<port+2>` until serving starts so rank 1 copies
  instead of re-downloading (falling back to Hugging Face if unreachable).
- **Config & RoCE auto-detection:** `DSV4_ROCE_HCAS` and `DSV4_ROCE_GID_INDEX`
  are auto-detected unless passed (`scripts/run.sh tp2 <rank> <rank0-ip>:29500 <hca-list> <gid-index>`)
  or set in `tp2.env`. Re-running with explicit args updates only those fields
  and preserves existing `tp2.env` settings (or run `scripts/run.sh tp2` to reuse
  `tp2.env` as-is).
- **Stop & trust boundary:** Run `scripts/stop.sh` on both Sparks. HTTP,
  rendezvous, RoCE, and the temporary `port + 2` sync port have no built-in
  TLS/auth — deploy only on an isolated network for **one trust group** (serving
  containers run as `root` with `--network host --ipc host` and shared `cache/`;
  see [`docs/reference.md#access-build-prerequisites-and-verification-status`](docs/reference.md#access-build-prerequisites-and-verification-status)).

## Documentation

- [Supported OpenAI API](docs/reference.md#supported-openai-api) — endpoints, parameters, and rejected options
- [Options (`DSV4_*` and env files)](docs/reference.md#options-dsv4_-and-env-files) — configuration, precision defaults, and opt-out snippet
- [Benchmarks](docs/reference.md#benchmarks) — `bench/` suites and context requirements
- [Repository Layout](docs/reference.md#repository-layout) & [Checks](docs/reference.md#checks)
- [Weights and Attribution](docs/reference.md#weights-and-attribution)

## License & Attribution

Apache-2.0 — see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE),
[`THIRD_PARTY.md`](THIRD_PARTY.md), [`third_party/LICENSES/`](third_party/LICENSES/),
and [`docs/reference.md#weights-and-attribution`](docs/reference.md#weights-and-attribution).
