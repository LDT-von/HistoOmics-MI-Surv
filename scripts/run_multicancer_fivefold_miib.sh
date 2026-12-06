#!/usr/bin/env bash
# Run the sixth arm (full-query MIIB) from scratch for one cancer and one fold.
#
# "From scratch" means the whole two-stage arm is trained inside this job:
#
#   stage 1  self-supervised pretraining of the joint fusion encoder
#            (MIIB_SETTINGS['ssl_epochs'] epochs)
#   stage 2  the frozen fusion CLS read-out, a linear discrete-hazard probe
#            (the plan's supervised epoch budget)
#
# Nothing is reused from an earlier run.  The encoder starts from random
# weights and the read-out starts from a zero-initialized probe, so the
# reported score belongs to this fold's own training.
#
# The fold requires an existing reference report and checkpoint for the
# archived cohort fingerprint and survival bins. The MIIB encoder starts fresh.

# Usage:
#   bash scripts/run_multicancer_fivefold_miib.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   INPUTS   input root with the fold inputs  (default /data1/decur_runs/MULTICANCER_5FOLD_INPUTS)
#   DEVICE   CUDA device                      (default cuda:0)
#   EPOCHS   supervised epoch budget          (default 35)
#   REFERENCE_ROOT  archived run root containing <cancer>_fold<fold>/reference
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash $0 <cancer> <fold> [output_root]" >&2
  exit 2
fi
cancer=$1
fold=$2
PY=${PY:-/data1/venv_cu128/bin/python}
INPUTS=${INPUTS:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS}
DEVICE=${DEVICE:-cuda:0}
EPOCHS=${EPOCHS:-35}
ROOT=${3:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

src="$INPUTS/${cancer}_fold${fold}"
[[ -d "$src" ]] || { echo "Missing fold inputs: $src" >&2; exit 2; }
for f in manifest.csv survival_reference.csv; do
  [[ -r "$src/$f" ]] || { echo "Missing input: $src/$f" >&2; exit 2; }
done

out="$ROOT/${cancer}_fold${fold}"
mkdir -p "$out"

reference="${REFERENCE_ROOT:-$ROOT}/${cancer}_fold${fold}/reference"
for f in report.json checkpoint.pt; do
  [[ -r "$reference/$f" ]] || { echo "Missing reference artifact: $reference/$f" >&2; exit 2; }
done

echo "[$cancer fold$fold] plan"
# The plan is always regenerated.  It records the source hash of the code that
# will run, and the run refuses to start when the current source no longer
# matches the plan, so a plan left over from an earlier revision must not be
# reused.  The generator refuses to overwrite an existing file, so the new
# plan is written beside it and then moved into place.
"$PY" comparison_fold0.py plan \
  --validation-curves \
  --epochs "$EPOCHS" \
  --manifest "$src/manifest.csv" \
  --survival-reference "$src/survival_reference.csv" \
  --reference-run "$reference" \
  --out "$out/plan.json.new" > /dev/null
mv "$out/plan.json.new" "$out/plan.json"
plan_sha=$(sha256sum "$out/plan.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

echo "[$cancer fold$fold] miib_full_query (from scratch: SSL then frozen-CLS probe)"
"$PY" -u comparison_fold0.py run "${common[@]}" --model miib_full_query \
  --out "$out/miib_full_query" > "$out/miib_full_query.log" 2>&1

echo "[$cancer fold$fold] summary"
"$PY" scripts/summarize_multicancer_miib.py \
  --root "$ROOT" --out "$ROOT/summary.csv" > /dev/null
printf 'Plan SHA256: %s\nSummary: %s/summary.csv\n' "$plan_sha" "$ROOT"
echo "[$cancer fold$fold] DONE"
