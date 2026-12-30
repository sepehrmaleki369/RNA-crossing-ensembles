#!/bin/bash
# Deep-ensemble baseline in the current pipeline. Starts after the ArchiveII chain, only if the GPU is free.
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$1 $(date)" >> logs/ens2_status.txt; }
until grep -q "ALL DONE" logs/archiveii_status.txt 2>/dev/null; do sleep 120; done
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then st "GPU busy (util=$util mem=$mem), not started"; exit 1; fi
for s in 1 2 3 4; do
  if [ -f models/ufold_real_TR0_seed$s/train_log.json ] && grep -q '"epoch": 29' models/ufold_real_TR0_seed$s/train_log.json; then st "seed $s already trained"; continue; fi
  $PY code/train_ufold_real.py --seed $s > logs/train_seed$s.log 2>&1 || { st "seed $s train FAILED"; exit 1; }
  st "seed $s trained"
done
M=""; for s in 0 1 2 3 4; do M="$M models/ufold_real_TR0_seed$s/best.pt"; done
OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py --datasets VL0 TS0 PDB_TS1 PDB_TS2 bpnew PDB_VL1 --out_prefix pred_scored2e --ens_models $M > logs/score_ens.log 2>&1 || { st "scores FAILED"; exit 1; }
st "scores done"
export CUDA_VISIBLE_DEVICES=
nice -n 5 $PY code/soft_constraints.py --prefix pred_scored2e --tests TS0 PDB_TS1+TS2 bpnew --tag _ens > logs/soft_ens.log 2>&1 || st "soft FAILED"
nice -n 5 $PY code/cparty_on_core.py --prefix pred_scored2e --tag _ens --tests TS0 PDB_TS1+TS2 bpnew > logs/cparty_ens.log 2>&1 || st "cparty FAILED"
nice -n 5 $PY code/gate_soft.py --prefix pred_scored2e --vl1_prefix pred_scored2e --tag _ens > logs/gate_ens.log 2>&1 || st "gate (k on VL0) FAILED"
nice -n 5 $PY code/gate_soft.py --k_on PDB_VL1 --prefix pred_scored2e --vl1_prefix pred_scored2e --tag _ens_kVL1 > logs/gate_ens_kVL1.log 2>&1 || st "gate (k on VL1) FAILED"
st "ALL DONE"
