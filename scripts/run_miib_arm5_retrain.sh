#!/usr/bin/env bash
# Retrain the fifth arm (miib_full_query) four times from scratch on BLCA
# fold 0 and check the two acceptance properties.
#
# The four runs are 3, 3, 17 and 29.  The two seed-3 runs check that the same
# initialization reproduces bit for bit across independent processes; the other
# two seeds check that the score survives a different initialization while
# the cohort, the batch order and the patch sampling stay fixed.
#
# The protocol seed is fixed in the plan and the initialization seed is the
# only thing that varies, so the donor reservation and therefore the 295
# patient training subset are identical in all four runs.
#
# Usage:
#   bash scripts/run_miib_arm5_retrain.sh <output_root>
#
# Environment overrides:
#   PY       interpreter                (default /data1/venv_cu128/bin/python)
#   INPUTS   fold input root           (default the multicancer fold0 inputs)
#   REFERENCE  completed reference run  (default the multicancer fold0 reference)
#   DEVICE   CUDA device               (default cuda:0)
#   SEEDS    space separated seeds     (default "3 3 17 29")
set -euo pipefail

ROOT=${1:-/data1/decur_runs/ARM5_RETRAIN_20261202}
PY=${PY:-/data1/venv_cu128/bin/python}
INPUTS=${INPUTS:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/blca_fold0}
REFERENCE=${REFERENCE:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold0/reference}
DEVICE=${DEVICE:-cuda:0}
SEEDS=${SEEDS:-"3 3 17 29"}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$ROOT/plans" "$ROOT/logs"

index=0
for seed in $SEEDS; do
  index=$((index+1))
  tag="seed${seed}_run${index}"
  plan="$ROOT/plans/plan_${tag}.json"
  out="$ROOT/${tag}"
  log="$ROOT/logs/${tag}.log"

  if [[ ! -f "$plan" ]]; then
    echo "[$tag] plan"
    "$PY" comparison_fold0.py plan \
      --routed-validation-curves \
      --init-seed "$seed" \
      --manifest "$INPUTS/manifest.csv" \
      --survival-reference "$INPUTS/survival_reference.csv" \
      --reference-run "$REFERENCE" \
      --out "$plan" > /dev/null
  fi
  plan_sha=$(sha256sum "$plan" | cut -d ' ' -f 1)

  if [[ -f "$out/report.json" ]]; then
    echo "[$tag] already complete, skipping"
    continue
  fi

  echo "[$tag] run"
  "$PY" -u comparison_fold0.py run \
    --plan "$plan" --plan-sha256 "$plan_sha" --device "$DEVICE" \
    --model miib_full_query --out "$out" > "$log" 2>&1
  echo "[$tag] done"
done

echo "all runs finished"
