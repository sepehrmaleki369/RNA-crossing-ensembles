#!/bin/bash
# v2 pair scores on raw UFold output (GPU, all 4 datasets). Starts only if the GPU is free.
cd "$(dirname "$0")/.."
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then echo "GPU busy (util=$util mem=$mem), not started $(date)" >> logs/score_v2_status.txt; exit 1; fi
PY=.conda-env/bin/python
OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py --max_seqs 4 --n_samples 2 > logs/score_v2_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/score_v2_status.txt
rm -f results/hfold/_smoke_pred_scored2_*.json results/analysis/_smoke_score_pairs_v2.json
[ $rc -ne 0 ] && exit 1
OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py > logs/score_v2.log 2>&1
echo "full exit $? $(date)" >> logs/score_v2_status.txt
