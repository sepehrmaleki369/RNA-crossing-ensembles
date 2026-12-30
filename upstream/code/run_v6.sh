#!/bin/bash
# v6: same as v5 for the main methods, plus per-sequence F1 saved for the gating analysis (CPU only).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
V=('SVD+rawprob+ViennaRNA-helix (ours v2)' 'MC+rawprob+ViennaRNA-helix' 'rawprob+ViennaRNA-helix' 'ViennaRNA-helix'
   'raw-prob-confident' 'MC-confident' 'SVD+rawprob (ours v2, no thermo)' 'MC+rawprob')
nice -n 10 $PY code/hfold_pipeline.py --procs 4 --max_seqs 5 --pred_prefix pred_scored2 --variants "${V[@]}" --summary _smoke_v6.json > logs/hfold_v6_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/v6_status.txt; rm -f results/hfold/_smoke_v6.json results/hfold/per_seq__smoke_v6.json
[ $rc -ne 0 ] && { echo "STOPPED after smoke failure" >> logs/v6_status.txt; exit 1; }
nice -n 5 $PY code/hfold_pipeline.py --procs 20 --pred_prefix pred_scored2 --variants "${V[@]}" --summary hfold_summary_v6.json > logs/hfold_v6.log 2>&1
echo "full v6 exit $? $(date)" >> logs/v6_status.txt
touch logs/V6_DONE
