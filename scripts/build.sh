#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Build the dsv4-serve container image using pinned CUDA images from upstream.lock.
#
# Usage: build.sh [tag]   (default dsv4-recipe:latest)
set -Eeuo pipefail
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"

[[ $# -le 1 ]] || die "usage: $0 [tag]"
tag=${1:-$IMAGE_TAG}
lock=$repo_root/upstream.lock
check_env "$lock"

cuda_devel_image=$(kv "$lock" CUDA_DEVEL_IMAGE)
cuda_runtime_image=$(kv "$lock" CUDA_RUNTIME_IMAGE)
cuda_arch=${DSV4_CUDA_ARCH:-sm_121a}

DOCKER_BUILDKIT=1 docker build -t "$tag" \
  --build-arg "CUDA_DEVEL_IMAGE=$cuda_devel_image" \
  --build-arg "CUDA_RUNTIME_IMAGE=$cuda_runtime_image" \
  --build-arg "DSV4_CUDA_ARCH=$cuda_arch" \
  "$repo_root"
echo "built $tag"
