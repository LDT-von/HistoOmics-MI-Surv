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
# The legacy parity reference run is NOT an input to this arm and NOT a
# checkpoint the arm consumes.  It is required only because the comparison
# plan records the reference report's model configuration, the train-fitted
# bin edges and the cohort input fingerprint.  The plan refuses to start
# when the current source no longer matches the plan, so the plan is always
# regenerated here.
#
# The attention policy is the explicit float32 CLS-row attention that the
# main branch uses.  The legacy nn.MultiheadAttention dispatches to Flash
# Attention on this GPU, whose backward reduces dq/dk/dv along the sequence
# in parallel, so the reduction order follows the thread schedule and two
# runs of the same code can differ.  The explicit attention is deterministic
# under torch.use_deterministic_algorithms(True).
#
# Usage:
#   bash scripts/run_multicancer_fivefold_miib.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   INPUTS   input root with the fold inputs  (default /data1/decur_runs/MULTICANCER_5FOLD_INPUTS)
#   DEVICE   CUDA device                      (default cuda:0)
#   GMT      pathway GMT                       (default the BLCA reference copy)
#   EPOCHS   supervised epoch budget          (default 35)
#   SKIP_REFERENCE  reuse an existing reference run instead of retraining it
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
EPOCHS=${EPOCHS:-35}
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
elif [[ "${SKIP_REFERENCE:-0}" == "1" ]]; then
  echo "[$cancer fold$fold] reference run is incomplete and SKIP_REFERENCE=1" >&2
  exit 2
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
  --epochs "$EPOCHS" \
  --manifest "$src/manifest.csv" \
  --survival-reference "$src/survival_reference.csv" \
  --reference-run "$out/reference" \
  --out "$out/plan.json.new" > /dev/null
mv "$out/plan.json.new" "$out/plan.json"
plan_sha=$(sha256sum "$out/plan.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

echo "[$cancer fold$fold] miib_full_query (from scratch: SSL then frozen-CLS probe)"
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
