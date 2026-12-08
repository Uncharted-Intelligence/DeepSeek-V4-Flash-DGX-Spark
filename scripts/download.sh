#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Download the pinned weights and FP6 overlay into a new <dir>
# with the built image. The files land in a private staging directory next to
# <dir> and move to <dir> only after the checksums pass. Relative paths are
# inside the repo.
#
# Usage: download.sh [--resume|--clean] [--from-peer <url>] [dir] [image]
#   defaults: dir=models/dsv4-flash, image=dsv4-recipe:latest
set -Eeuo pipefail
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"

usage="usage: $0 [--resume|--clean] [--from-peer <url>] [dir] [image]"
resume=0
clean=0
peer_url=''
while [[ $# -gt 0 ]]; do
  case $1 in
    --resume) resume=1; shift ;;
    --clean) clean=1; shift ;;
    --from-peer)
      [[ $# -ge 2 ]] || die "$usage"
      peer_url=$2
      shift 2
      ;;
    --from-peer=*)
      peer_url=${1#*=}
      shift
      ;;
    --) shift; break ;;
    --*) die "unknown option: $1" ;;
    *) break ;;
  esac
done
(( resume && clean )) && die "cannot combine --resume and --clean"
[[ $# -le 2 ]] || die "$usage"
if [[ -n $peer_url ]]; then
  [[ $peer_url == http://* || $peer_url == https://* ]] || die "peer URL must start with http:// or https://: $peer_url"
  peer_url=${peer_url%/}
fi

image=${2:-$IMAGE_TAG}
lock=$repo_root/upstream.lock
check_env "$lock"
repo=$(kv "$lock" MODEL_REPO)
revision=$(kv "$lock" MODEL_REVISION)
[[ $repo =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "MODEL_REPO must be <owner>/<name>: $repo"
[[ $revision =~ ^[0-9a-f]{40}$ ]] || die "MODEL_REVISION must be a full commit sha: $revision"

stage=''
raw_dir=${1:-models/dsv4-flash}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n $stage && -d $stage ]]; then
    local entries=() other=0 entry name
    shopt -s nullglob dotglob
    entries=("$stage"/*)
    shopt -u nullglob dotglob
    for entry in "${entries[@]}"; do
      name=${entry##*/}
      if [[ $name != . && $name != .. && $name != .dsv4-revision ]]; then
        other=1
        break
      fi
    done
    if (( ! other )); then
      rm -f "$stage/.dsv4-revision"
      rmdir "$stage" 2>/dev/null || true
    elif ! rmdir "$stage" 2>/dev/null; then
      if [[ -n ${expected_rev:-} && ! -f $stage/.dsv4-revision ]]; then
        rm -f "$stage/.dsv4-revision"
        printf '%s\n' "$expected_rev" > "$stage/.dsv4-revision" || true
      fi
      echo "partial download kept in $stage" >&2
      echo "resume with: $0 --resume $raw_dir (or discard with: $0 --clean $raw_dir, or rm -rf \"$stage\")" >&2
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

dir=$(repo_path "$raw_dir")
while [[ $dir == */ && $dir != / ]]; do dir=${dir%/}; done
[[ $dir != / ]] || die "download directory cannot be /"
parent=$(dirname "$dir")
base=$(basename "$dir")
mkdir -p "$parent"
[[ ! -e $dir && ! -L $dir ]] || die "$dir exists; pick a new directory"

expected_rev="$repo@$revision"
shopt -s nullglob
partials=("$parent/.$base.partial."*)
shopt -u nullglob

if (( clean )); then
  if (( ${#partials[@]} > 0 )); then
    rm -rf -- "${partials[@]}"
  fi
  stage=$(mktemp -d "$parent/.$base.partial.XXXXXX")
  printf '%s\n' "$expected_rev" > "$stage/.dsv4-revision"
elif (( resume )); then
  if (( ${#partials[@]} == 0 )); then
    die "no partial download found for $dir; run without --resume"
  elif (( ${#partials[@]} > 1 )); then
    printf 'multiple partial downloads found for %s:\n' "$dir" >&2
    printf '  %s\n' "${partials[@]}" >&2
    die "remove stale partial directories or re-run with --clean"
  fi
  cand=${partials[0]}
  [[ -d $cand ]] || die "partial entry is not a directory: $cand; run with --clean or remove it"
  if [[ ! -f $cand/.dsv4-revision ]]; then
    die "partial download $cand is missing .dsv4-revision; run with --clean or rm -rf \"$cand\""
  fi
  cand_rev=$(<"$cand/.dsv4-revision")
  if [[ $cand_rev != "$expected_rev" ]]; then
    die "partial download $cand revision ($cand_rev) does not match $expected_rev; run with --clean or rm -rf \"$cand\""
  fi
  stage=$cand
else
  if (( ${#partials[@]} > 0 )); then
    echo "warning: existing partial download(s) found for $dir:" >&2
    printf '  %s\n' "${partials[@]}" >&2
    echo "use --resume to continue an existing partial download or --clean to discard old partials" >&2
  fi
  stage=$(mktemp -d "$parent/.$base.partial.XXXXXX")
  printf '%s\n' "$expected_rev" > "$stage/.dsv4-revision"
fi

download_from_peer() {
  local url=$1 dst=$2 rev=$3
  local poll_sec=${DSV4_PEER_POLL_SEC:-2}
  local connect_retries=${DSV4_PEER_CONNECT_RETRIES:-5}
  local connect_attempt=0 peer_seen=0 notified=0 status_line peer_state peer_rev line rel

  while true; do
    if ! status_line=$(curl -fsS --noproxy '*' --connect-timeout 3 -m 10 "$url/status" 2>/dev/null); then
      if (( ! peer_seen && connect_attempt < connect_retries )); then
        if (( connect_attempt == 0 )); then
          echo "waiting for peer $url..." >&2
        fi
        connect_attempt=$((connect_attempt + 1))
        sleep "$poll_sec"
        continue
      fi
      echo "peer $url unavailable; falling back to Hugging Face" >&2
      return 1
    fi
    peer_seen=1
    read -r peer_state peer_rev <<< "$status_line"
    if [[ $peer_rev != "$rev" ]]; then
      echo "peer revision mismatch ($peer_rev != $rev); falling back to Hugging Face" >&2
      return 1
    fi
    if [[ $peer_state == ready ]]; then
      break
    elif [[ $peer_state == downloading ]]; then
      if (( ! notified )); then
        echo "waiting for peer $url to finish downloading weights..." >&2
        notified=1
      fi
      sleep "$poll_sec"
    else
      echo "unexpected peer state ($peer_state); falling back to Hugging Face" >&2
      return 1
    fi
  done

  echo "copying verified weights from peer $url..." >&2
  while IFS= read -r line || [[ -n $line ]]; do
    [[ -n $line ]] || continue
    rel=${line#*  }
    if [[ $rel == "$line" || -z $rel ]]; then
      echo "malformed manifest entry; falling back to Hugging Face" >&2
      return 1
    fi
    if ! curl -fsS --noproxy '*' --create-dirs -o "$dst/$rel" "$url/files/$rel"; then
      echo "peer transfer failed for $rel; falling back to Hugging Face" >&2
      return 1
    fi
  done < "$repo_root/model.sha256"

  if ! (cd "$dst" && sha256sum --check --strict "$repo_root/model.sha256"); then
    echo "peer checksum verification failed; falling back to Hugging Face" >&2
    return 1
  fi
}

already_verified=0
if (( resume )) && [[ -s $repo_root/model.sha256 ]] \
  && check_out=$(cd "$stage" && sha256sum --check --strict "$repo_root/model.sha256" 2>/dev/null); then
  already_verified=1
  [[ -z $check_out ]] || printf '%s\n' "$check_out"
fi

downloaded_from_peer=0
if (( ! already_verified )); then
  if [[ -n $peer_url ]] && download_from_peer "$peer_url" "$stage" "$expected_rev"; then
    downloaded_from_peer=1
  else
    docker_env=(-e HF_HOME=/tmp/hf -e HF_HUB_DISABLE_XET=1 -e HOME=/tmp -e USER=dsv4
                -e REPO="$repo" -e REVISION="$revision")
    docker_mounts=(-v "$stage:/tmp/out")
    if [[ -n ${HF_TOKEN:-} ]]; then
      docker_env+=(-e HF_TOKEN)
    else
      token_file=${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token}
      if [[ -f $token_file && -r $token_file ]]; then
        docker_mounts+=(-v "$token_file:/tmp/hf/token:ro")
      fi
    fi

    tty_args=()
    if [[ -t 1 ]]; then
      tty_args=(-t)
    fi

    docker run --rm ${tty_args[@]+"${tty_args[@]}"} --entrypoint python3 --user "$(id -u):$(id -g)" \
      "${docker_env[@]}" \
      "${docker_mounts[@]}" "$image" -c '
import os
from huggingface_hub import HfApi, snapshot_download
HfApi().repo_info(os.environ["REPO"], revision=os.environ["REVISION"])
snapshot_download(os.environ["REPO"], revision=os.environ["REVISION"], local_dir="/tmp/out")
'

    (cd "$stage" && sha256sum --check --strict "$repo_root/model.sha256")
  fi
fi

[[ ! -e $dir && ! -L $dir ]] || die "$dir appeared during the download; files are in $stage"
rm -f "$stage/.dsv4-revision"
mv_rc=0
if mv --version >/dev/null 2>&1; then
  mv -T "$stage" "$dir" || mv_rc=$?
else
  mv "$stage" "$dir" || mv_rc=$?
fi
if (( mv_rc != 0 )); then
  if [[ -d $stage && -n ${expected_rev:-} ]]; then
    printf '%s\n' "$expected_rev" > "$stage/.dsv4-revision"
  fi
  exit "$mv_rc"
fi
if (( downloaded_from_peer )); then
  curl -fsS --noproxy '*' -m 5 -X POST "$peer_url/synced" >/dev/null 2>&1 || true
fi
echo "weights ready: $dir"
