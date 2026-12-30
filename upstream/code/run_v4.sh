#!/bin/bash
# v4: decoding fix, failure reasons, rescue step (CPU only, no GPU). Same scored inputs as v3.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
nice -n 10 $PY code/hfold_pipeline.py --procs 4 --max_seqs 5 --pred_prefix pred_scored --summary _smoke_v4.json > logs/hfold_v4_smoke.log 2>&1
rc=$?; echo "smoke exit $rc $(date)" >> logs/v4_status.txt; rm -f results/hfold/_smoke_v4.json
[ $rc -ne 0 ] && { echo "STOPPED after smoke failure" >> logs/v4_status.txt; exit 1; }
nice -n 5 $PY code/hfold_pipeline.py --procs 16 --pred_prefix pred_scored --summary hfold_summary_v4.json > logs/hfold_v4.log 2>&1
echo "full v4 exit $? $(date)" >> logs/v4_status.txt
touch logs/V4_DONE
