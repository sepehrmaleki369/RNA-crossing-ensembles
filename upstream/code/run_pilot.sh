#!/bin/bash
# RNA pilot: retrain UFold on real TR0 (VL0 picks the epoch), then the uncertainty evaluation.
cd "$(dirname "$0")/.."
echo "pilot started $(date)" > logs/pilot_status.txt
OMP_NUM_THREADS=8 .conda-env/bin/python code/train_ufold_real.py --epochs 30 --seed 0 > logs/train_seed0.log 2>&1
echo "training exit $? $(date)" >> logs/pilot_status.txt
OMP_NUM_THREADS=8 .conda-env/bin/python code/eval_uncertainty_rna.py --tag pilot > logs/eval_pilot.log 2>&1
echo "evaluation exit $? $(date)" >> logs/pilot_status.txt
touch logs/PILOT_DONE
