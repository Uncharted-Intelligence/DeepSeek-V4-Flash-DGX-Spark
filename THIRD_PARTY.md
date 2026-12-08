# Third-Party Attributions and Licenses

`dsv4-recipe` is licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE)). This file lists third-party components, algorithms, format
implementations, runtime tools, and Cargo dependencies used in this repository.

## 1. Models, Kernels, and Algorithmic Attributions

| Component | Source / Author | Pinned Revision | License | Where used |
|---|---|---|---|---|
| ExLlamaV3 | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), Copyright (c) 2025 Turboderp | `1a572759cac402190a9a2b4e0d2cd0bed08c0896` | MIT ([`exllamav3-MIT.txt`](third_party/LICENSES/exllamav3-MIT.txt)) | EXL3 2-bit trellis format (`mcg`/`mul1` codebooks, 128-element Hadamard transform `had128`, trellis strip packing) in `crates/dsv4-exl3/` and `crates/dsv4-loader/` |
| Marlin / vLLM | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) (Copyright (C) Marlin.2024 Elias Frantar), Neural Magic, [vllm-project/vllm](https://github.com/vllm-project/vllm) | Marlin `1f25790bdd49fba53106164a24666dade68d7c90` / vLLM `752a3a504485790a2e8491cacbb35c137339ad34` | Apache-2.0 | `marlin_fp8_dequant` adapted from `csrc/libtorch_stable/quantization/marlin/dequant.h` (BF16 bit-packing and `2^120` exponent-bias scale trick) in `crates/dsv4-exl3/csrc/wfmt_dense.cu` and `crates/dsv4-loader/src/weights.rs`; `deepseek_yarn` scaling in `crates/dsv4-attn/src/rope.rs`; `vllm:*` Prometheus `/metrics` names in `crates/dsv4-core/src/metrics.rs` and `crates/dsv4-server/` |
| b12x / SparkInfer / RoCEnante | [local-inference-lab/b12x](https://github.com/local-inference-lab/b12x), Luke Alonso & Local Inference Lab contributors | `b58f34eaf978277621efced6678e6713fd7122e4` | Apache-2.0 | Adapted `crates/dsv4-comm/csrc/roce_proxy.c` (derived from `b12x/comm/roce/_roce_proxy.c`, modified by Uncharted Intelligence) and device-initiated RoCE collective design in `crates/dsv4-comm/`; `stage_release_fence` (`crates/dsv4-exl3/csrc/exl3_common.cuh`), SM121a MoE scheduling in `crates/dsv4-exl3/`, and Green Context / PDL patterns in `crates/dsv4-cuda/` |
| TensorFold | [ashhart/TensorFold](https://github.com/ashhart/TensorFold), Copyright 2026 TensorFold contributors | `4325322f10fea6f61a73a532b63a6eb677bff9f0` | Apache-2.0 | `dsv4_l2pf_kernel` paced L2 prefetch design pattern in `crates/dsv4-cuda/csrc/dsv4_cuda_shims.cu` and rank-local greedy argmax design inspiration in `crates/dsv4-comm/csrc/roce_argmax.cu` (`wfmt` container and `e2m3rel32` packing are Uncharted Intelligence's own, not from TensorFold; E2M3 is the standard 6-bit element encoding) |
| DeepSeek V4 Flash (`DSpark`) | [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), Copyright (c) 2023 DeepSeek | `7872f01b1d1fe23eabc4c98b48bffcef5a386062` | MIT ([`deepseek-MIT.txt`](third_party/LICENSES/deepseek-MIT.txt)) | DeepSeek-V4-Flash Sparse MLA, SWA, YaRN RoPE (`inference/model.py`), mHC, `sqrtsoftplus` router top-k, built-in 3-layer MTP speculative architecture (`DSpark`), chat/DSML encoding (`encoding/encoding_dsv4.py`) in `crates/dsv4-attn/`, `crates/dsv4-exl3/`, `crates/dsv4-loader/src/tokenizer.rs`, and `crates/dsv4-server/src/dsml.rs`, and the eight unmodified fixture files (`test_input_1.json`..`test_input_4.json`, `test_output_1.txt`..`test_output_4.txt`) in `crates/dsv4-loader/tests/fixtures/` copied verbatim from `encoding/tests/` at commit `7872f01b1d1fe23eabc4c98b48bffcef5a386062` under MIT (`third_party/LICENSES/deepseek-MIT.txt`) |
| ForeSpark (method) | [facebookresearch/ForeSpark](https://github.com/facebookresearch/ForeSpark) (method paper: arXiv:2611.13442) | N/A (clean-room; upstream ref `66077334d562e1f919c1eb7fea7371de5836e173`) | Apache-2.0 (clean-room Rust implementation; upstream repo is CC BY-NC 4.0) | Independent clean-room Rust implementation in `crates/dsv4-model/src/drafter/confgate.rs` (`ConfGate` / `allocate_forespark_draft_widths`) inspired by the ForeSpark adaptive draft-depth method (arXiv:2611.13442); no code or data from `facebookresearch/ForeSpark` was used |
| Sinkhorn-Knopp | Standard iterative matrix scaling | N/A (standard algorithm) | Public domain algorithm | Doubly-stochastic mHC mixing normalization in `crates/dsv4-exl3/csrc/exl3_ops.cu` and `crates/dsv4-exl3/src/cpu_ref.rs` |
| SplitMix64 / FNV-1a / FxHash | Sebastiano Vigna (SplitMix64, CC0), Fowler-Noll-Vo (FNV-1a, public domain), rustc FxHash | N/A (standard algorithm) | Public domain / CC0 | Deterministic test seeds, router hashing, and prefix-cache block hashing in `crates/dsv4-exl3/` and `crates/dsv4-model/` |
| SafeTensors & `.npy`/`.npz` parsers | Clean-room Rust implementations | N/A (clean-room) | Apache-2.0 | `crates/dsv4-loader/src/safetensors.rs` and `crates/dsv4-loader/src/npz.rs` implement the public binary formats directly |

### Internal Names and Format Provenance

- **`DSpark`**: DeepSeek V4 Flash's built-in 3-layer MTP speculative drafter architecture (`dspark_*` config fields in `config.json`). Note `dspark_conf_feat_head.npz` is an optional confidence-feature head file excluded from the 18-entry `model.sha256` manifest and optionally loaded locally by `dsv4-loader` when present in the model directory (`scripts/download.sh` fetches the full pinned Hugging Face snapshot and verifies the 18 files listed in `model.sha256`).
- **`EdgeAgent`**: Uncharted Intelligence internal name for ragged per-request draft-width packing (`sum_r (1 + k_r) <= 24`) in `crates/dsv4-model/src/drafter/confgate.rs`.
- **`wfmt` (`e2m3rel32`/`e2m2rel32`/`e2m1rel32`)**: Uncharted Intelligence's own container and block-wise packing/kernels (`crates/dsv4-exl3/csrc/wfmt_dense.cu`, `crates/dsv4-loader/src/weights.rs`), using standard 6-/5-/4-bit element encodings (such as standard 6-bit E2M3).

## 2. Weights, Shipped Benchmark Prompt, Container Runtime, and Benchmark Clients

- **Pinned weights**: [`uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6`](https://huggingface.co/uncharted-intelligence/DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1-fp6) (pinned in `upstream.lock`), based on `deepseek-ai/DeepSeek-V4-Flash-0731` (`7872f01b1d1fe23eabc4c98b48bffcef5a386062`, MIT; [`third_party/LICENSES/deepseek-MIT.txt`](third_party/LICENSES/deepseek-MIT.txt)), with intermediate 2-bit EXL3 routed-expert quantization attributed to `wrldsuksgo2mars` / T.J. Purtell (`DeepSeek-V4-Flash-0731-EXL3-K2-calibrated-v1`), whose original model card, license grant, and calibration corpus details cannot be independently verified from public sources. Uncharted Intelligence supplies the FP6 (`e2m3rel32`) dense overlay (`fp6/`). `dspark_conf_feat_head.npz` is excluded from the 18-entry `model.sha256` manifest and is optionally loaded locally by `dsv4-loader` when present in the model directory (`scripts/download.sh` fetches the full pinned Hugging Face snapshot and verifies the 18 files listed in `model.sha256`).
- **Shipped benchmark prompt**: `bench/data/purrformance.txt` (Apache-2.0, Copyright (c) 2026 Uncharted Intelligence; authored in-house by the Uncharted Intelligence team on 2026-12-06 with no external upstream source).

- **CUDA Runtime & Toolkit**: `nvidia/cuda:13.0.2-devel-ubuntu24.04` and `nvidia/cuda:13.0.2-runtime-ubuntu24.04` (NVIDIA Deep Learning Container License), plus Ubuntu 24.04 system packages (`libibverbs1`, `ibverbs-providers`, `python3`, `ca-certificates`).
- **`huggingface-hub==0.34.4`** (Apache-2.0): installed in the runtime container image for `scripts/download.sh`.
- **`llama-benchy==0.4.0`** (MIT), **`aiperf==0.13.0`** (Apache-2.0), and **`scipy==1.17.1`** (BSD-3-Clause): installed on demand in `.bench-venv/` by `scripts/bench-setup.sh`.
- **Downloaded benchmark inputs** (fetched at runtime by `bench/`):
  - [Spec-Bench](https://github.com/hemingkx/Spec-Bench) questions (Apache-2.0 repository; underlying benchmarks under their own terms) — pinned by SHA-256 (`bench/suite.py`)
  - `mtp9` prompts ([am17an gist](https://gist.github.com/am17an/228edfb84ed082aa88e3865d6fa27090)) — pinned by SHA-256 (`bench/suite.py`)
  - Project Gutenberg *The Adventures of Sherlock Holmes* (public domain, used by `llama-benchy`) — normalized book text pinned by SHA-256 (`bench/benchy.py`)
  - SemiAnalysis `cc-traces-weka-062126-256k` traces (Apache-2.0) — `aiperf==0.13.0` does not accept a dataset revision flag, so `bench/agentx.py` verifies the upstream `main` commit (`8fecd2fc56694469f758f0afbbb6335ad3043740`) before and after execution, pre-stages and verifies the pinned `traces.jsonl` SHA-256 (`e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`), isolates `HF_HOME` under `cache/bench/`, and checks any downloaded Hub `refs/main` and snapshot `traces.jsonl` digest in that isolated cache after each run.

## 3. Direct Rust Workspace Dependencies (`Cargo.toml` / `Cargo.lock`)

| Crate | License |
|---|---|
| `axum` (`0.8`) | MIT |
| `bytemuck` (`1.18`) | Zlib OR Apache-2.0 OR MIT |
| `clap` (`4`) | MIT OR Apache-2.0 |
| `futures-util` (`0.3`) | MIT OR Apache-2.0 |
| `half` (`2.4`) | MIT OR Apache-2.0 |
| `libc` (`0.2`) | MIT OR Apache-2.0 |
| `memmap2` (`0.9`) | MIT OR Apache-2.0 |
| `rayon` (`1.10`) | MIT OR Apache-2.0 |
| `serde` (`1`), `serde_json` (`1`) | MIT OR Apache-2.0 |
| `thiserror` (`2`) | MIT OR Apache-2.0 |
| `tokenizers` (`0.21`) | Apache-2.0 |
| `tokio` (`1`) | MIT |
| `tracing` (`0.1`), `tracing-subscriber` (`0.3`) | MIT |
| `zip` (`2`) | MIT |
