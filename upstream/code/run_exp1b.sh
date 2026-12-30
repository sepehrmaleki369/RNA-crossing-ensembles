#!/bin/bash
# Rerun experiment 1 (CParty on v2 cores) with the ':' parsing fix, after experiment 2 finishes.
cd "$(dirname "$0")/.."
until grep -q "cparty v3 exit" logs/exp2_status.txt 2>/dev/null; do sleep 30; done
cp results/analysis/cparty_on_core.json results/analysis/cparty_on_core_before_parse_fix.json
CUDA_VISIBLE_DEVICES= nice -n 5 .conda-env/bin/python code/cparty_on_core.py > logs/cparty_on_core_fixed.log 2>&1
echo "exp1 rerun exit $? $(date)" >> logs/exp2_status.txt
