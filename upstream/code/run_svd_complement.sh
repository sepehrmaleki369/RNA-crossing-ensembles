#!/bin/bash
# VL0-only test: does SVD add information beyond UFold's raw probability? GPU, starts only if free.
cd "$(dirname "$0")/.."
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then echo "GPU busy (util=$util mem=$mem), not started $(date)" >> logs/svd_complement_status.txt; exit 1; fi
PY=.conda-env/bin/python
OMP_NUM_THREADS=4 $PY code/svd_complement.py --n_seqs 4 --n_samples 2 > logs/svd_complement_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/svd_complement_status.txt
[ $rc -ne 0 ] && exit 1
OMP_NUM_THREADS=4 $PY code/svd_complement.py > logs/svd_complement.log 2>&1
echo "full exit $? $(date)" >> logs/svd_complement_status.txt
