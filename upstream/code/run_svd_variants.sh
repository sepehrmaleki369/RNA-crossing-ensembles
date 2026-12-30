#!/bin/bash
# VL0-only SVD-variant sweep on the GPU. Starts only if the GPU is free right now.
cd "$(dirname "$0")/.."
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then echo "GPU busy (util=$util mem=$mem), not started $(date)" >> logs/svd_variants_status.txt; exit 1; fi
PY=.conda-env/bin/python
OMP_NUM_THREADS=4 $PY code/svd_variants.py --n_seqs 3 --n_samples 2 > logs/svd_variants_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/svd_variants_status.txt
[ $rc -ne 0 ] && exit 1
OMP_NUM_THREADS=4 $PY code/svd_variants.py > logs/svd_variants.log 2>&1
echo "full exit $? $(date)" >> logs/svd_variants_status.txt
touch logs/SVD_VARIANTS_DONE
