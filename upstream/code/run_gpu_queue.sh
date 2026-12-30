#!/bin/bash
# GPU queue (started by wait_for_free_gpu_then.sh): 1) bpRNA structure samples (~1 h GPU), then start the bpRNA
# CPU features + uncertainty comparison in the background; 2) the ArchiveII deep ensemble (run_aii_ensemble.sh).
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$1 $(date)" >> logs/bp_unc_status.txt; }
OMP_NUM_THREADS=4 $PY code/struct_samples_bp_gpu.py > logs/struct_samples_bp.log 2>&1 && st "bp samples done" || st "bp samples FAILED"
( CUDA_VISIBLE_DEVICES= $PY code/lofo_tools.py --bp > logs/lofo_tools_bp.log 2>&1 && st "bp features done" || st "bp features FAILED"
  CUDA_VISIBLE_DEVICES= $PY code/lofo_unc_ablation.py --bp > logs/unc_ablation_bp.txt 2>&1 && CUDA_VISIBLE_DEVICES= $PY code/lofo_unc_ablation.py --bp --with_contrafold > logs/unc_ablation_bp_cf.txt 2>&1 && st "bp ablation done" || st "bp ablation FAILED" ) &
code/run_aii_ensemble.sh
wait
st "QUEUE DONE"
