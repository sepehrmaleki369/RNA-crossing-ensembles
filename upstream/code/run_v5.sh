#!/bin/bash
# v5: v2 raw-output scores + fair baselines + rescue step (CPU only, no GPU).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
V=('SVD-confident' 'prob-confident' 'MC-confident' 'ViennaRNA-helix' 'SVD+ViennaRNA-helix (ours)'
   'raw-prob-confident' 'SVD+rawprob (ours v2, no thermo)' 'MC+rawprob' 'rawprob+ViennaRNA-helix'
   'SVD+rawprob+ViennaRNA-helix (ours v2)' 'MC+rawprob+ViennaRNA-helix')
nice -n 10 $PY code/hfold_pipeline.py --procs 4 --max_seqs 5 --pred_prefix pred_scored2 --variants "${V[@]}" --summary _smoke_v5.json > logs/hfold_v5_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/v5_status.txt; rm -f results/hfold/_smoke_v5.json
[ $rc -ne 0 ] && { echo "STOPPED after smoke failure" >> logs/v5_status.txt; exit 1; }
nice -n 5 $PY code/hfold_pipeline.py --procs 20 --pred_prefix pred_scored2 --variants "${V[@]}" --summary hfold_summary_v5.json > logs/hfold_v5.log 2>&1
echo "full v5 exit $? $(date)" >> logs/v5_status.txt
touch logs/V5_DONE
