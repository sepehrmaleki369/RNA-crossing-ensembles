#!/bin/bash
# Experiment 2 inputs: PDB VL1 predictions (GPU), ViennaRNA column (CPU), v3 scores fitted on VL0+VL1 (GPU).
cd "$(dirname "$0")/.."
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then echo "GPU busy (util=$util mem=$mem), not started $(date)" >> logs/v3scores_status.txt; exit 1; fi
PY=.conda-env/bin/python
OMP_NUM_THREADS=4 $PY code/predict_pairs.py --datasets PDB_VL1 > logs/predict_vl1.log 2>&1; echo "predict VL1 exit $? $(date)" >> logs/v3scores_status.txt
CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py > logs/prep_vl1.log 2>&1; echo "prep VL1 exit $? $(date)" >> logs/v3scores_status.txt
OMP_NUM_THREADS=4 $PY code/score_pairs_v3.py > logs/score_v3.log 2>&1; echo "scores v3 exit $? $(date)" >> logs/v3scores_status.txt
