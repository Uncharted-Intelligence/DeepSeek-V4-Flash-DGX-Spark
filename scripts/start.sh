#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Start the server from an env file (see configs/). On rank 0, wait until
# /health answers. On two Sparks, start rank 0 first (or both within ~60s;
# rank 1 retries TCP rendezvous to rank 0 for ~60s, while rank 0 waits up to
# START_TIMEOUT=3600s). Run scripts/stop.sh on both Sparks to stop a TP=2
# deployment.
#
# Usage: start.sh <env-file>
set -Eeuo pipefail
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"

[[ $# -eq 1 && -f $1 ]] || die "usage: $0 <env-file>"
env_file=$1
check_env "$env_file"

image=$(kv "$env_file" IMAGE)
model_dir=$(kv "$env_file" MODEL_DIR)
cache_dir=$(kv "$env_file" CACHE_DIR)
model_dir=$(repo_path "$model_dir")
cache_dir=$(repo_path "$cache_dir")
nnodes=$(kv "$env_file" NNODES)
[[ $nnodes =~ ^[1-9][0-9]*$ ]] || die "NNODES must be a positive integer: $nnodes"
tp_size=$(kv "$env_file" TP_SIZE)
[[ $tp_size =~ ^[1-9][0-9]*$ ]] || die "TP_SIZE must be a positive integer: $tp_size"
rank=0
if grep -q '^TP_RANK=' "$env_file"; then rank=$(kv "$env_file" TP_RANK); fi
[[ $rank == 0 || $rank == 1 ]] || die "TP_RANK must be 0 or 1: $rank"
case "$tp_size:$nnodes:$rank" in
  1:1:0 | 2:2:0 | 2:2:1) ;;
  *)
    die "unsupported topology (TP_SIZE=$tp_size, NNODES=$nnodes, TP_RANK=$rank): supported are TP_SIZE=1 NNODES=1 TP_RANK=0 or TP_SIZE=2 NNODES=2 TP_RANK=0|1"
    ;;
esac
if (( tp_size > 1 )); then
  kv "$env_file" RENDEZVOUS >/dev/null
fi
timeout=${START_TIMEOUT:-3600}
[[ $timeout =~ ^[1-9][0-9]{0,5}$ ]] || die "START_TIMEOUT must be a number of seconds: $timeout"
if [[ $rank == 0 ]]; then
  host=$(kv "$env_file" DSV4_HOST)
  port=$(kv "$env_file" DSV4_PORT)
  if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    die "DSV4_PORT must be a valid TCP port (1-65535): $port"
  fi
  [[ $host == 0.0.0.0 ]] && host=127.0.0.1
  url=http://$host:$port
fi
ib_dev=${INFINIBAND_DEV:-/dev/infiniband}
device_args=()
if [[ -d $ib_dev ]]; then
  device_args=(--device "$ib_dev:/dev/infiniband")
elif (( tp_size > 1 || nnodes > 1 )); then
  die "$ib_dev not found (required when NNODES=$nnodes)"
fi
dma_dev=${CPU_DMA_LATENCY_DEV:-/dev/cpu_dma_latency}
if [[ -c $dma_dev ]]; then
  device_args+=(--device "$dma_dev:/dev/cpu_dma_latency")
fi
[[ -d $model_dir ]] || die "MODEL_DIR not found: $model_dir"
mkdir -p "$cache_dir"
if container_exists; then
  die "container $DSV4_CONTAINER exists: run scripts/stop.sh first"
fi
if [[ $rank == 0 ]] && curl -fs --noproxy '*' -m 5 -o /dev/null "$url/health"; then
  die "something already answers on $url"
fi

docker run -d --name "$DSV4_CONTAINER" --restart no --no-healthcheck \
  --gpus all --network host --ipc host \
  ${device_args[@]+"${device_args[@]}"} \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 --ulimit stack=67108864:67108864 \
  -v "$cache_dir:/cache/huggingface" \
  -v "$model_dir:/models/dsv4:ro" \
  --env-file "$env_file" -e MODEL_PATH=/models/dsv4 \
  "$image" >/dev/null

running() { [[ $(docker inspect -f '{{.State.Running}}' "$DSV4_CONTAINER" 2>/dev/null) == true ]]; }

if [[ $rank == 1 ]]; then
  sleep 1
  if ! running; then
    docker logs --tail 50 "$DSV4_CONTAINER" >&2 || true
    die "rank 1 server exited"
  fi
  echo "rank 1 started (logs: docker logs -f $DSV4_CONTAINER)"
  exit 0
fi

deadline=$((SECONDS + timeout))
echo "waiting for $url/health (logs: docker logs -f $DSV4_CONTAINER)"
probe() { local left=$((deadline - SECONDS)); (( left > 0 )) && curl -fs --noproxy '*' -m $(( left < 10 ? left : 10 )) -o /dev/null "$url/health"; }
until probe; do
  if ! running; then
    docker logs --tail 50 "$DSV4_CONTAINER" >&2 || true
    die "server exited"
  fi
  left=$((deadline - SECONDS))
  if (( left <= 0 )); then
    docker logs --tail 50 "$DSV4_CONTAINER" >&2 || true
    die "no /health after ${timeout}s (container still running; run scripts/stop.sh)"
  fi
  sleep $(( left < 10 ? left : 10 ))
done
running || die "server exited"
echo "ready: $url/v1"
