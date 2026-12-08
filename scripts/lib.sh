# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Helpers shared by the scripts. Source it; do not run it.
# shellcheck shell=bash

unset CDPATH
# shellcheck disable=SC2034  # used by the scripts that source this file
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export DSV4_CONTAINER=dsv4-recipe
export IMAGE_TAG=${IMAGE_TAG:-dsv4-recipe:latest}

die() { echo "$*" >&2; exit 1; }

# repo_path PATH: PATH if absolute, else PATH inside the repo.
repo_path() { if [[ $1 == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$repo_root/$1"; fi; }

# container_exists: true if the recipe's container exists; docker errors abort.
container_exists() {
  local names
  names=$(docker container ls -a --filter "name=^${DSV4_CONTAINER}\$" --format '{{.Names}}') \
    || die "docker failed"
  [[ -n $names ]]
}

# kv FILE KEY: print the value of KEY=value from FILE (no shell evaluation).
kv() {
  local line value='' found=0
  while IFS= read -r line || [[ -n $line ]]; do
    if [[ $line == "$2="* ]]; then
      value=${line#*=}
      found=1
    fi
  done < "$1"
  (( found )) || die "$1: $2 is not set"
  [[ -n $value ]] || die "$1: $2 is empty"
  printf '%s\n' "$value"
}

# check_env FILE: fail on CRLF, invalid/indented lines, quoted values, or unfilled <...> values.
check_env() {
  local file=$1 line key lineno=0 nl=$'\n'
  local bad_syntax='' bad_quote='' bad_placeholder=''
  local re_ok='^[[:space:]]*(#.*)?$|^[A-Za-z_][A-Za-z0-9_]*='
  local re_quote='^[A-Za-z_][A-Za-z0-9_]*=(".*"|'\''.*'\'')$'
  local re_placeholder='^[A-Za-z_][A-Za-z0-9_]*=.*<[^>]*>'
  while IFS= read -r line || [[ -n $line ]]; do
    lineno=$((lineno + 1))
    [[ $line != *$'\r'* ]] || die "$file: has CRLF line endings"
    if [[ ! $line =~ $re_ok ]]; then
      bad_syntax+="${bad_syntax:+$nl}$file:$lineno"
    elif [[ $line =~ $re_quote ]]; then
      key=${line%%=*}
      bad_quote+="${bad_quote:+$nl}$file:$lineno: $key"
    elif [[ $line =~ $re_placeholder ]]; then
      key=${line%%=*}
      bad_placeholder+="${bad_placeholder:+$nl}$file:$lineno: $key"
    fi
  done < "$file"
  [[ -z $bad_syntax ]] || die "$file: expected KEY=value lines:$nl$bad_syntax"
  [[ -z $bad_quote ]] || die "$file: do not quote values:$nl$bad_quote"
  [[ -z $bad_placeholder ]] || die "$file: fill in these values first:$nl$bad_placeholder"
}
