#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
python_bin=${PY:-/data1/venv_cu128/bin/python}
fold=${FOLD_LABEL:-blca_fold2}
input_dir=${INPUT_DIR:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/$fold}
device=${DEVICE:-cuda:0}
destination=${OUT:-/data1/decur_runs/HISTOOMICS_PAIR_${fold}_$(date +%Y%m%d_%H%M%S)}

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export HISTOOMICS_PAIR_COMMIT
HISTOOMICS_PAIR_COMMIT=$(git -C "$repo" rev-parse HEAD)

if [[ -n "${ARCHIVED_RUN:-}" ]]; then
    optional=(--archived-run "$ARCHIVED_RUN" --rna-scale none --patches "${PATCHES:-4096}")
else
    optional=(--rna-scale clamp --patches "${PATCHES:-256}")
fi
printf 'Commit: %s\nReport: %s/report.json\n' "$HISTOOMICS_PAIR_COMMIT" "$destination"
exec "$python_bin" -B -u "$here/probe_pair.py" \
    --manifest "$input_dir/manifest.csv" \
    --survival-reference "$input_dir/survival_reference.csv" \
    --fold-label "$fold" --out "$destination" --device "$device" \
    --epochs "${PROBE_EPOCHS:-10}" "${optional[@]}"
