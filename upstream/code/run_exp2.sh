#!/bin/bash
# Experiment 2 (CPU): soft constraints with v3 scores (fitted on VL0+VL1), weights chosen on VL0+VL1,
# then CParty on those cores.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
nice -n 5 $PY code/soft_constraints.py --prefix pred_scored3 --select_on VL0+PDB_VL1 --tag _v3 > logs/soft_constraints_v3.log 2>&1
echo "soft v3 exit $? $(date)" >> logs/exp2_status.txt
nice -n 5 $PY code/cparty_on_core.py --prefix pred_scored3 --tag _v3 > logs/cparty_on_core_v3.log 2>&1
echo "cparty v3 exit $? $(date)" >> logs/exp2_status.txt
