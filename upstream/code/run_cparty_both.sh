#!/bin/bash
# CParty on cores, with the ':' parsing fix and the args fix: experiment 2 (v3 cores) then experiment 1 (v2 cores).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
nice -n 5 $PY code/cparty_on_core.py --prefix pred_scored3 --tag _v3 > logs/cparty_on_core_v3.log 2>&1
echo "cparty v3 (rerun) exit $? $(date)" >> logs/cparty_both_status.txt
nice -n 5 $PY code/cparty_on_core.py > logs/cparty_on_core_fixed.log 2>&1
echo "cparty v2 (parse fix) exit $? $(date)" >> logs/cparty_both_status.txt
