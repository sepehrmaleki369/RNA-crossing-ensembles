#!/bin/bash
# v3: new pair scores (CPU), smoke test, then the full folding experiment (CPU only, no GPU).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
OMP_NUM_THREADS=2 nice -n 10 $PY code/analysis_selection.py > logs/analysis_selection.log 2>&1
echo "scores exit $? $(date)" >> logs/v3_status.txt
nice -n 10 $PY code/hfold_pipeline.py --procs 4 --max_seqs 5 --pred_prefix pred_scored --summary _smoke_v3.json > logs/hfold_v3_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/v3_status.txt; rm -f results/hfold/_smoke_v3.json
[ $rc -ne 0 ] && { echo "STOPPED after smoke failure" >> logs/v3_status.txt; exit 1; }
nice -n 5 $PY code/hfold_pipeline.py --procs 16 --pred_prefix pred_scored --summary hfold_summary_v3.json > logs/hfold_v3.log 2>&1
echo "full v3 exit $? $(date)" >> logs/v3_status.txt
touch logs/V3_DONE
