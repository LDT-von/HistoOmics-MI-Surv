#!/usr/bin/env bash
# Run the five routed arms plus the standalone MIIB arm for one cancer and one
# fold of the multi-cancer five-fold protocol.
#
# The five-arm comparison needs a completed legacy parity reference run for
# the SAME fold, because the reference supplies the model configuration, the
# train-fitted bin edges and the cohort input fingerprint.  The reference is
# therefore produced first, and the five arms are then compared against it.
#
# Usage:
#   bash scripts/run_multicancer_fivefold_fold.sh <cancer> <fold> [output_root]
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
if [[ -e "$out" ]]; then
  echo "Refusing an existing run directory: $out" >&2
  exit 2
fi
mkdir -p "$out"

# The pathway GMT is copied next to the fold so the run directory records the
# exact pathway set that produced it.
cp -- "$GMT" "$out/combine_signatures.gmt"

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

echo "[$cancer fold$fold] plan"
"$PY" comparison_fold0.py plan \
  --routed-validation-curves \
  --manifest "$src/manifest.csv" \
  --survival-reference "$src/survival_reference.csv" \
  --reference-run "$out/reference" \
  --out "$out/plan.json"
plan_sha=$(sha256sum "$out/plan.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

echo "[$cancer fold$fold] stage-0"
"$PY" -u comparison_fold0.py run "${common[@]}" --model routed_stage0 \
  --out "$out/stage0" > "$out/stage0.log" 2>&1
stage0="$out/stage0/checkpoint.pt"
stage0_sha=$(sha256sum "$stage0" | cut -d ' ' -f 1)

runs=()
for arm in routed_ru_nll routed_ru_aux routed_s_nll routed_s_miib; do
  echo "[$cancer fold$fold] $arm"
  "$PY" -u comparison_fold0.py run "${common[@]}" --model "$arm" \
    --stage0 "$stage0" --stage0-sha256 "$stage0_sha" \
    --out "$out/$arm" > "$out/$arm.log" 2>&1
  runs+=("$out/$arm")
done
echo "[$cancer fold$fold] miib_full_query"
"$PY" -u comparison_fold0.py run "${common[@]}" --model miib_full_query \
  --out "$out/miib_full_query" > "$out/miib_full_query.log" 2>&1
runs+=("$out/miib_full_query")

echo "[$cancer fold$fold] summary"
"$PY" comparison_fold0.py summary --runs "${runs[@]}" --out "$out/summary.json"
printf 'Plan SHA256: %s\nStage-0 SHA256: %s\nSummary: %s/summary.json\n' \
  "$plan_sha" "$stage0_sha" "$out"
echo "[$cancer fold$fold] DONE"
