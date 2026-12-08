# Built by scripts/build.sh, which passes CUDA_DEVEL_IMAGE, CUDA_RUNTIME_IMAGE,
# and DSV4_CUDA_ARCH from upstream.lock / environment.
ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:6a0e31b59e70890446f2c17356d6efc0d54260090a8c63d6ca7c2ad049db95d2

FROM ${CUDA_DEVEL_IMAGE} AS builder
ARG DSV4_CUDA_ARCH=sm_121a
SHELL ["/bin/bash", "-Eeuo", "pipefail", "-c"]

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl pkg-config libibverbs-dev && \
    rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain stable --profile minimal

ENV PATH="/root/.cargo/bin:${PATH}" \
    CUDA_HOME=/usr/local/cuda \
    DSV4_CUDA_ARCH=${DSV4_CUDA_ARCH}

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p dsv4-server --bin dsv4-serve && \
    cp target/release/dsv4-serve /usr/local/bin/dsv4-serve

FROM ${CUDA_RUNTIME_IMAGE} AS runtime
SHELL ["/bin/bash", "-Eeuo", "pipefail", "-c"]

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates libibverbs1 ibverbs-providers python3 python3-pip && \
    pip3 install --no-cache-dir --break-system-packages huggingface-hub==0.34.4 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/dsv4-serve /usr/local/bin/dsv4-serve
COPY scripts/entrypoint.sh /usr/local/bin/dsv4-entrypoint
COPY LICENSE NOTICE THIRD_PARTY.md /opt/dsv4-recipe/
COPY third_party/LICENSES /opt/dsv4-recipe/third_party/LICENSES

RUN chmod +x /usr/local/bin/dsv4-entrypoint

ENTRYPOINT ["/usr/local/bin/dsv4-entrypoint"]

LABEL org.opencontainers.image.vendor="Uncharted Intelligence" \
      org.opencontainers.image.licenses="Apache-2.0"
