#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export HISTOOMICS_SOURCE_COMMIT
HISTOOMICS_SOURCE_COMMIT=$(git -C "$repo" rev-parse HEAD)

exec "${PY:-/data1/venv_cu128/bin/python}" -B -u "$repo/scripts/run_multicancer_readouts.py" "$@"
