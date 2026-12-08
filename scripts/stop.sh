#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Stop and remove the local server container started by start.sh.
# On two Sparks (TP=2), run scripts/stop.sh on both hosts (rank 0 and rank 1).
set -Eeuo pipefail
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"

if container_exists; then
  docker stop -t 60 "$DSV4_CONTAINER" >/dev/null
  docker rm "$DSV4_CONTAINER" >/dev/null
  echo "stopped $DSV4_CONTAINER"
else
  echo "$DSV4_CONTAINER is not running"
fi
