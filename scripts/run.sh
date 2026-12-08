#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Initialize config, build/download if missing, and start serving.
# Usage:
#   scripts/run.sh tp1
#   scripts/run.sh tp2 <rank> <rank0-ip>:<port> [roce-hcas] [roce-gid-index]
#   scripts/run.sh tp2                    (reuse existing tp2.env)
set -Eeuo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=scripts/lib.sh
source "$script_dir/lib.sh"

usage() {
  die "usage:
  $0 tp1
  $0 tp2 <rank> <rank0-ip>:<port> [roce-hcas] [roce-gid-index]
  $0 tp2"
}

write_tp2_env() {
  local src=$1 dst=$2 rank=$3 rv=$4 hcas=${5:-} gid=${6:-}
  local in_file=$src tmp='' line
  local seen_rank=0 seen_rv=0 seen_hcas=0 seen_gid=0
  if [[ -f $dst ]]; then
    in_file=$dst
  fi
  tmp=$(mktemp "${dst}.XXXXXX")
  trap 'rm -f "${tmp:-}"' EXIT
  {
    while IFS= read -r line || [[ -n $line ]]; do
      case $line in
        TP_RANK=*)
          printf 'TP_RANK=%s\n' "$rank"
          seen_rank=1
          ;;
        RENDEZVOUS=*)
          printf 'RENDEZVOUS=%s\n' "$rv"
          seen_rv=1
          ;;
        DSV4_ROCE_HCAS=*)
          if [[ -n $hcas ]]; then
            printf 'DSV4_ROCE_HCAS=%s\n' "$hcas"
            seen_hcas=1
          elif [[ $in_file == "$dst" ]]; then
            printf '%s\n' "$line"
            seen_hcas=1
          fi
          ;;
        DSV4_ROCE_GID_INDEX=*)
          if [[ -n $gid ]]; then
            printf 'DSV4_ROCE_GID_INDEX=%s\n' "$gid"
            seen_gid=1
          elif [[ $in_file == "$dst" ]]; then
            printf '%s\n' "$line"
            seen_gid=1
          fi
          ;;
        *)
          printf '%s\n' "$line"
          ;;
      esac
    done < "$in_file"
    if (( ! seen_rank )); then printf 'TP_RANK=%s\n' "$rank"; fi
    if (( ! seen_rv )); then printf 'RENDEZVOUS=%s\n' "$rv"; fi
    if [[ -n $hcas ]] && (( ! seen_hcas )); then printf 'DSV4_ROCE_HCAS=%s\n' "$hcas"; fi
    if [[ -n $gid ]] && (( ! seen_gid )); then printf 'DSV4_ROCE_GID_INDEX=%s\n' "$gid"; fi
  } > "$tmp"
  check_env "$tmp"
  mv "$tmp" "$dst"
  tmp=''
  trap - EXIT
}

sync_pid=''
sync_state=''
cleanup_sync() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n $sync_pid ]]; then
    kill "$sync_pid" 2>/dev/null || true
    wait "$sync_pid" 2>/dev/null || true
  fi
  [[ -z $sync_state ]] || rm -rf "$sync_state"
  exit "$rc"
}

[[ $# -ge 1 ]] || usage
mode=$1
case $mode in
  tp1)
    [[ $# -eq 1 ]] || usage
    env_file=$repo_root/tp1.env
    [[ -f $env_file ]] || cp "$repo_root/configs/tp1.env.example" "$env_file"
    ;;
  tp2)
    env_file=$repo_root/tp2.env
    if [[ $# -eq 1 ]]; then
      [[ -f $env_file ]] || die "$env_file not found; run: $0 tp2 <rank> <rank0-ip>:<port>"
    elif (( $# >= 3 && $# <= 5 )); then
      [[ $2 == 0 || $2 == 1 ]] || die "rank must be 0 or 1: $2"
      write_tp2_env "$repo_root/configs/tp2.env.example" "$env_file" \
        "$2" "$3" "${4:-${DSV4_ROCE_HCAS:-}}" "${5:-${DSV4_ROCE_GID_INDEX:-}}"
    else
      usage
    fi
    ;;
  *) usage ;;
esac

check_env "$env_file"
image=$(kv "$env_file" IMAGE)
model_dir=$(repo_path "$(kv "$env_file" MODEL_DIR)")

if ! docker image inspect "$image" >/dev/null 2>&1; then
  "$script_dir/build.sh" "$image"
fi

if [[ $mode == tp1 ]]; then
  if [[ ! -d $model_dir ]]; then "$script_dir/download.sh" "$model_dir" "$image"; fi
  exec "$script_dir/start.sh" "$env_file"
fi

rank=$(kv "$env_file" TP_RANK)
rv=$(kv "$env_file" RENDEZVOUS)
[[ $rv == *:* ]] || die "RENDEZVOUS must be <host>:<port>: $rv"
rv_port=${rv##*:}
rv_host_raw=${rv%:*}
rv_bind=${rv_host_raw#[}
rv_bind=${rv_bind%]}
if [[ ! $rv_port =~ ^[1-9][0-9]{0,4}$ ]] || (( 10#$rv_port < 1 || 10#$rv_port > 65533 )); then
  die "RENDEZVOUS port must be in 1..=65533: $rv_port"
fi
sync_port=$((10#$rv_port + 2))
sync_url="http://${rv_host_raw}:${sync_port}"

if [[ $rank == 1 ]]; then
  if [[ ! -d $model_dir ]]; then "$script_dir/download.sh" --from-peer "$sync_url" "$model_dir" "$image"; fi
  exec "$script_dir/start.sh" "$env_file"
fi

lock=$repo_root/upstream.lock
check_env "$lock"
expected_rev="$(kv "$lock" MODEL_REPO)@$(kv "$lock" MODEL_REVISION)"

sync_state=$(mktemp -d)
trap cleanup_sync EXIT INT TERM
if [[ -d $model_dir ]]; then touch "$sync_state/ready"; fi

python3 "$script_dir/peer_sync.py" \
  "$rv_bind" "$sync_port" "$model_dir" "$repo_root/model.sha256" "$expected_rev" "$sync_state" &
sync_pid=$!
for ((i = 0; i < 50; i++)); do
  if [[ -f $sync_state/listening ]]; then break; fi
  kill -0 "$sync_pid" 2>/dev/null || die "peer weight server failed on ${rv_bind}:${sync_port}"
  sleep 0.1
done
[[ -f $sync_state/listening ]] || die "peer weight server timed out on ${rv_bind}:${sync_port}"
echo "serving verified weights to peer at $sync_url"

if [[ ! -d $model_dir ]]; then
  "$script_dir/download.sh" "$model_dir" "$image"
  touch "$sync_state/ready"
fi

if [[ -f $sync_state/peer_seen && ! -f $sync_state/peer_synced ]]; then
  echo "waiting for rank 1 to finish copying weights from $sync_url..."
  elapsed=0
  while [[ ! -f $sync_state/peer_synced ]] && (( elapsed < ${START_TIMEOUT:-3600} )); do
    kill -0 "$sync_pid" 2>/dev/null || break
    sleep 1
    elapsed=$((elapsed + 1))
  done
fi

"$script_dir/start.sh" "$env_file"
