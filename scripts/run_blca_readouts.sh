#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
fold=${1:-0}
if [[ ! "$fold" =~ ^[0-4]$ ]]; then
    printf 'Usage: bash %s [fold 0–4]\n' "$0" >&2
    exit 2
fi

label=blca_fold${fold}
input=${INPUT_DIR:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/$label}
out=${OUT:-/data1/decur_runs/HISTOOMICS_FOUR_CLS_${label}_$(date +%Y%m%d_%H%M%S)}
python_bin=${PY:-/data1/venv_cu128/bin/python}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export HISTOOMICS_SOURCE_COMMIT
HISTOOMICS_SOURCE_COMMIT=$(git -C "$repo" rev-parse HEAD)

printf 'Commit: %s\nInputs: %s\nReport: %s/report.json\n' "$HISTOOMICS_SOURCE_COMMIT" "$input" "$out"
exec "$python_bin" -B -u "$repo/scripts/train_four_cls.py" \
    --manifest "$input/manifest.csv" --survival-reference "$input/survival_reference.csv" \
    --fold-label "$label" --out "$out" --device "${DEVICE:-cuda:0}" --seed "${SEED:-3}" \
    --patches "${PATCHES:-4096}" --ssl-epochs "${SSL_EPOCHS:-20}" --probe-epochs "${PROBE_EPOCHS:-15}"
