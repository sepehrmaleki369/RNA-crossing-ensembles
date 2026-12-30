#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
py=.conda-env/bin/python
if [[ ! -f results/analysis/extended/smoke/outer_23s/.done ]]; then
    "$py" -u code/strict_archive.py --smoke
fi
"$py" -u code/strict_archive.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$py" -u code/strict_reports.py
