#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: bash $0 [previous-fold0-plan.json]" >&2
  exit 2
fi
previous_plan=$(realpath -e "${1:-/data1/decur_runs/ROUTED_MATCHED_FOUR_ARM_FOLD0_20261130_1125/plan.json}")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/data1/venv_cu128/bin/python
"$py" -c 'from matplotlib.backends.backend_agg import FigureCanvasAgg'
out=$(mktemp -d "/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Output directory: $out"

"$py" - "$previous_plan" "$out/plan.json" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

previous = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
new_plan = Path(sys.argv[2])
subprocess.run([
    sys.executable, "comparison_fold0.py", "plan", "--routed-validation-curves",
    "--manifest", previous["manifest"], "--survival-reference", previous["survival_reference"],
    "--reference-run", previous["reference_run"], "--out", str(new_plan),
], check=True)
current = json.loads(new_plan.read_text(encoding="utf-8"))
for key in ("file_sha256", "cohort_input_sha256", "order_sha256", "double_labels_sha256", "bin_edges"):
    if current["inputs"][key] != previous["inputs"][key]:
        sys.exit(f"Five-arm input differs from previous plan: {key}")
PY

plan_sha=$(sha256sum "$out/plan.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan.json" --plan-sha256 "$plan_sha" --device cuda:0)
"$py" -u comparison_fold0.py run "${common[@]}" --model routed_stage0 \
  --out "$out/stage0" 2>&1 | tee "$out/stage0.log"
stage0="$out/stage0/checkpoint.pt"
stage0_sha=$(sha256sum "$stage0" | cut -d ' ' -f 1)

runs=()
for arm in routed_ru_nll routed_ru_aux routed_s_nll routed_s_miib; do
  "$py" -u comparison_fold0.py run "${common[@]}" --model "$arm" \
    --stage0 "$stage0" --stage0-sha256 "$stage0_sha" --out "$out/$arm" 2>&1 | tee "$out/$arm.log"
  runs+=("$out/$arm")
done
"$py" -u comparison_fold0.py run "${common[@]}" --model miib_full_query \
  --out "$out/miib_full_query" 2>&1 | tee "$out/miib_full_query.log"
runs+=("$out/miib_full_query")
"$py" comparison_fold0.py summary --runs "${runs[@]}" --out "$out/summary.json"
printf 'Plan SHA256: %s\nStage-0 SHA256: %s\nSummary: %s/summary.json\n' "$plan_sha" "$stage0_sha" "$out"
