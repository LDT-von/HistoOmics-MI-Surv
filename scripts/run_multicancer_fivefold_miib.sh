#!/usr/bin/env bash
# Run the MIIB full-query arm for one cancer and one fold of the multi-cancer
# five-fold protocol.
#
# The MIIB arm is the strongest arm of the five-arm comparison on the
# validated BLCA fold 0 reference (Harrell C 0.7021 at the prespecified final
# epoch, against 0.6712 for the second best arm).  It is also self-contained:
# it starts from random weights, pretrains the fusion encoder with the
# self-supervised objectives and then trains the frozen-fusion survival probe.
# It does not consume the stage-0 checkpoint or any of the routed arms.
#
# The plan still needs the completed legacy parity reference run for the SAME
# fold, because the reference supplies the model configuration, the train
# fitted bin edges and the cohort input fingerprint.  A reference that already
# exists is reused, so an interrupted queue can be restarted without paying
# for the reference run twice.
#
# Usage:
#   bash scripts/run_multicancer_fivefold_miib.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   INPUTS   input root with the fold inputs  (default /data1/decur_runs/MULTICANCER_5FOLD_INPUTS)
#   DEVICE   CUDA device                      (default cuda:0)
#   GMT      pathway GMT                       (default the BLCA reference copy)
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
GMT=${GMT:-/data1/decur_runs/PARITY_DCT_FOLD0/combine_signatures.gmt}
ROOT=${3:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

src="$INPUTS/${cancer}_fold${fold}"
[[ -d "$src" ]] || { echo "Missing fold inputs: $src" >&2; exit 2; }
for f in manifest.csv survival_reference.csv genes.txt; do
  [[ -r "$src/$f" ]] || { echo "Missing input: $src/$f" >&2; exit 2; }
done
[[ -r "$GMT" ]] || { echo "Missing pathway GMT: $GMT" >&2; exit 2; }

out="$ROOT/${cancer}_fold${fold}"
mkdir -p "$out"

# The pathway GMT is copied next to the fold so the run directory records the
# exact pathway set that produced it.
cp -n -- "$GMT" "$out/combine_signatures.gmt" 2>/dev/null || true

# The reference run is reused when it already completed, so a restart of the
# queue does not repeat the 30 epoch reference training.  The reference is
# complete when its report carries the full 30 epoch history and the
# checkpoint the plan needs for the input fingerprint.
if "$PY" - "$out/reference" <<'PYCHECK'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = run / 'report.json'
if not report.is_file() or not (run / 'checkpoint.pt').is_file():
    raise SystemExit(1)
try:
    data = json.loads(report.read_text(encoding='utf-8'))
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
history = data.get('history')
if not isinstance(history, list) or len(history) != 30:
    raise SystemExit(1)
raise SystemExit(0)
PYCHECK
then
  echo "[$cancer fold$fold] reference run already complete, reusing it"
else
  echo "[$cancer fold$fold] reference run"
  "$PY" train_pathway_parity.py \
    --manifest "$src/manifest.csv" \
    --survival-reference "$src/survival_reference.csv" \
    --genes "$src/genes.txt" \
    --pathways "$out/combine_signatures.gmt" \
    --out "$out/reference" \
    --num-patches 4096 --n-bins 4 --alpha-surv 0.5 --epochs 30 \
    --patient-batch-size 8 --patch-chunk-size 4096 --disable-auxiliary \
    --legacy-architecture \
    --rna-scale-policy none --lr 0.0005 --weight-decay 0.0005 --seed 3 \
    --endpoint DSS --time-unit months \
    --split-name "5fold/${cancer}/fold_${fold}" \
    --device "$DEVICE" > "$out/reference.log" 2>&1
fi

echo "[$cancer fold$fold] plan"
# The plan is always regenerated.  It records the source hash of the code that
# will run, and the run refuses to start when the current source no longer
# matches the plan, so a plan left over from an earlier revision must not be
# reused.  The generator refuses to overwrite an existing file, so the new
# plan is written beside it and then moved into place.
"$PY" comparison_fold0.py plan \
  --routed-validation-curves \
  --manifest "$src/manifest.csv" \
  --survival-reference "$src/survival_reference.csv" \
  --reference-run "$out/reference" \
  --out "$out/plan.json.new" > /dev/null
mv "$out/plan.json.new" "$out/plan.json"
plan_sha=$(sha256sum "$out/plan.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

echo "[$cancer fold$fold] miib_full_query"
"$PY" -u comparison_fold0.py run "${common[@]}" --model miib_full_query \
  --out "$out/miib_full_query" > "$out/miib_full_query.log" 2>&1

echo "[$cancer fold$fold] summary"
# The general comparison summary refuses a single arm, because it compares the
# arms against each other and expects the full five arm set.  This queue runs
# only the MIIB arm, so the fold summary is built from that arm's own report.
"$PY" scripts/summarize_multicancer_miib.py \
  --root "$ROOT" --out "$ROOT/summary.csv" > /dev/null
printf 'Plan SHA256: %s\nSummary: %s/summary.csv\n' "$plan_sha" "$out"
echo "[$cancer fold$fold] DONE"
