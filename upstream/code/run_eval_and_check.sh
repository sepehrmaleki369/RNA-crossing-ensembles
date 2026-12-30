#!/bin/bash
# Everything pending, run once the GPU is free (started by wait_for_free_gpu.sh).
cd "$(dirname "$0")/.."
OMP_NUM_THREADS=8 .conda-env/bin/python code/eval_uncertainty_rna.py --tag pilot > logs/eval_pilot.log 2>&1
echo "evaluation exit $? $(date)" >> logs/pilot_status.txt
.conda-env/bin/python code/reproduce_ufold_published.py > logs/reproduce.log 2>&1
echo "reproduction check exit $? $(date)" >> logs/pilot_status.txt
OMP_NUM_THREADS=8 .conda-env/bin/python code/predict_pairs.py > logs/predict_pairs.log 2>&1
echo "pair predictions exit $? $(date)" >> logs/pilot_status.txt
nice -n 5 .conda-env/bin/python code/hfold_pipeline.py --procs 16 > logs/hfold.log 2>&1
echo "hierarchical folding exit $? $(date)" >> logs/pilot_status.txt
touch logs/PILOT_DONE2
