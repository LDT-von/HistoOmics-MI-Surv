#!/usr/bin/env bash
set -euo pipefail
umask 077
export RISK_PAIRED_START="$(date +%s)"
cd "$(dirname "$0")"
[[ $# -eq 0 && $(pwd -P) =~ ^/data1/HistoOmics-risk_paired234\.[a-zA-Z0-9]{8}$ && ! -e .git ]] || {
    echo 'Use a fresh /data1/HistoOmics-risk_paired234.XXXXXXXX archive' >&2
    exit 2
}
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo 'BLCA lock busy' >&2; exit 1; }
[[ ! -e risk_paired234 && ! -e risk_paired234.log && ! -e .started ]] || exit 1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export NOON_BASE_DIR=/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234
export PYTHONUNBUFFERED=1
unset NOON_FIXED_DIR PYTHONPATH
exec /data1/venv_cu128/bin/python -B -u -m scripts.risk_paired_guard
