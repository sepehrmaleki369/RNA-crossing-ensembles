#!/bin/bash
# bpRNA-new (new Rfam families) benchmark for the decided pipeline. GPU steps start only if the GPU is free.
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$1 $(date)" >> logs/bpnew_status.txt; }
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then st "GPU busy (util=$util mem=$mem), not started"; exit 1; fi
OMP_NUM_THREADS=4 $PY code/predict_pairs.py --datasets bpnew --max_seqs 3 > logs/predict_bpnew_smoke.log 2>&1 || { st "smoke FAILED"; exit 1; }
st "smoke ok"
OMP_NUM_THREADS=4 $PY code/predict_pairs.py --datasets bpnew > logs/predict_bpnew.log 2>&1; st "predict exit $?"
CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py bpnew > logs/prep_bpnew.log 2>&1; st "vienna column exit $?"
OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py --datasets VL0 TS0 PDB_TS1 PDB_TS2 bpnew --out_prefix pred_scored2b > logs/score_bpnew.log 2>&1; st "scores exit $?"
export CUDA_VISIBLE_DEVICES=
nice -n 5 $PY code/soft_constraints.py --prefix pred_scored2b --tests TS0 PDB_TS1+TS2 bpnew --tag _bpnew > logs/soft_bpnew.log 2>&1; st "soft constraints exit $?"
nice -n 5 $PY code/cparty_on_core.py --prefix pred_scored2b --tag _bpnew --tests TS0 PDB_TS1+TS2 bpnew > logs/cparty_bpnew.log 2>&1; st "cparty on cores exit $?"
nice -n 5 $PY code/cparty_baselines.py --prefix pred_scored2b --tests bpnew --tag _bpnew > logs/cparty_baselines_bpnew.log 2>&1; st "cparty baselines exit $?"
st "ALL DONE"
