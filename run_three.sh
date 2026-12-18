#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
py=/data1/venv_cu128/bin/python
pkg=SingleC_3C_F1_B32_P4096_E20.pyz
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$py" -B build_shared4096.py --server
"$py" -I -B "$pkg" --smoke
for cancer in blca skcm hnsc; do
    echo "$cancer"
    DSS_CANCER="$cancer" "$py" -I -u -B "$pkg" --run
done
echo COMPLETE
