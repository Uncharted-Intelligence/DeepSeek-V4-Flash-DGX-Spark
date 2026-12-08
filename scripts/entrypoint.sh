#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Container entrypoint for dsv4-serve. Translates container environment
# variables into CLI flags and forwards any extra arguments.
set -Eeuo pipefail

extra_args=("$@")
has_arg() {
  local flag=$1 a
  for a in ${extra_args[@]+"${extra_args[@]}"}; do
    if [[ $a == "$flag" || $a == "$flag="* ]]; then
      return 0
    fi
  done
  return 1
}

model_path=${MODEL_PATH:-${DSV4_MODEL_DIR:-/models/dsv4}}
effective_model_path=$model_path
i=0
while (( i < ${#extra_args[@]} )); do
  a=${extra_args[i]}
  case "$a" in
    --)
      break
      ;;
    --model-dir=*|--model=*)
      effective_model_path=${a#*=}
      ;;
    --model-dir|--model)
      if (( i + 1 < ${#extra_args[@]} )); then
        i=$((i + 1))
        effective_model_path=${extra_args[i]}
      fi
      ;;
  esac
  i=$((i + 1))
done
while [[ $effective_model_path == */ && $effective_model_path != / ]]; do
  effective_model_path=${effective_model_path%/}
done
wfmt_path="${effective_model_path%/}/fp6/wfmt.json"

host=${DSV4_HOST:-127.0.0.1}
port=${DSV4_PORT:-8000}
served_model_name=${SERVED_MODEL_NAME:-deepseek-v4-flash}

args=()
if ! has_arg --model-dir && ! has_arg --model; then
  args+=(--model-dir "$model_path")
fi
if ! has_arg --host && ! has_arg --bind; then
  args+=(--host "$host")
fi
if ! has_arg --port && ! has_arg --bind; then
  args+=(--port "$port")
fi
if ! has_arg --served-model-name; then
  args+=(--served-model-name "$served_model_name")
fi

if [[ -n ${TP_SIZE:-} ]] && ! has_arg --tp-size; then args+=(--tp-size "$TP_SIZE"); fi
if [[ -n ${TP_RANK:-} ]] && ! has_arg --tp-rank; then args+=(--tp-rank "$TP_RANK"); fi

rendezvous=${RENDEZVOUS:-${DSV4_RENDEZVOUS:-}}
if [[ -n $rendezvous ]] && ! has_arg --rendezvous; then args+=(--rendezvous "$rendezvous"); fi

if [[ -n ${MAX_MODEL_LEN:-} ]] && ! has_arg --max-model-len; then args+=(--max-model-len "$MAX_MODEL_LEN"); fi
if [[ -n ${MAX_NUM_SEQS:-} ]] && ! has_arg --max-num-seqs; then args+=(--max-num-seqs "$MAX_NUM_SEQS"); fi
if [[ -n ${KV_CACHE_BUDGET_GIB:-} ]] && ! has_arg --kv-cache-budget-gib; then args+=(--kv-cache-budget-gib "$KV_CACHE_BUDGET_GIB"); fi
if [[ -n ${KV_HEADROOM_GIB:-} ]] && ! has_arg --kv-headroom-gib; then args+=(--kv-headroom-gib "$KV_HEADROOM_GIB"); fi
if [[ -n ${PREFILL_CHUNK_SIZE:-} ]] && ! has_arg --prefill-chunk-size; then args+=(--prefill-chunk-size "$PREFILL_CHUNK_SIZE"); fi
if [[ -n ${DECODE_YIELD_CHUNK_SIZE:-} ]] && ! has_arg --decode-yield-chunk-size; then args+=(--decode-yield-chunk-size "$DECODE_YIELD_CHUNK_SIZE"); fi
if [[ -n ${DSV4_DEVICE:-} ]] && ! has_arg --device; then args+=(--device "$DSV4_DEVICE"); fi

roce_hcas=${DSV4_ROCE_HCAS:-${DSV4_ROCE_HCA:-}}
if [[ -n $roce_hcas ]] && ! has_arg --roce-hcas; then args+=(--roce-hcas "$roce_hcas"); fi
if [[ -n ${DSV4_ROCE_GID_INDEX:-} ]] && ! has_arg --roce-gid-index; then args+=(--roce-gid-index "$DSV4_ROCE_GID_INDEX"); fi

if ! has_arg --wfmt && [[ -z ${DSV4_WFMT:-} ]]; then
  fp6=${DSV4_FP6:-on}
  case "$fp6" in
    [Oo][Ff][Ff]|0|[Ff][Aa][Ll][Ss][Ee]) ;;
    *)
      if [[ -f "$wfmt_path" ]]; then
        args+=(--wfmt "$wfmt_path")
      else
        echo "warning: DSV4_FP6=$fp6 enabled, but $wfmt_path was not found; continuing without --wfmt" >&2
      fi
      ;;
  esac
fi

exec dsv4-serve ${args[@]+"${args[@]}"} ${extra_args[@]+"${extra_args[@]}"}
