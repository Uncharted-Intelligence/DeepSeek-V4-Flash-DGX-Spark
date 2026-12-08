#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
#
# Install the pinned benchmark dependencies (llama-benchy, aiperf, scipy) into a venv for
# python3 -m bench. They run on the machine that sends the requests, not in
# the image. Relative paths are inside the repo.
#
# Usage: bench-setup.sh [venv]   (default .bench-venv)
# PYTHON picks the interpreter (default python3); aiperf 0.13.0 needs 3.11 to 3.13.
set -Eeuo pipefail
# shellcheck source=scripts/lib.sh
source "$(dirname "$0")/lib.sh"

[[ $# -le 1 ]] || die "usage: $0 [venv]"
venv=$(repo_path "${1:-.bench-venv}")
python=${PYTHON:-python3}
"$python" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' \
  || die "$python is not Python 3.11 to 3.13 (aiperf 0.13.0 needs one); set PYTHON"
"$python" -m venv "$venv"
"$venv/bin/pip" install --disable-pip-version-check 'llama-benchy==0.4.0' 'aiperf==0.13.0' 'scipy==1.17.1'
echo "benchmark clients in $venv/bin"
