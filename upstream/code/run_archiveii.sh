#!/bin/bash
# ArchiveII leave-one-family-out (Szikszai et al. 2022 splits). Per family F: train UFold on the other
# families, choose everything on F's validation split, report on held-out family F. Starts after the
# bpRNA-new chain has finished its GPU steps, and only if the GPU is then free.
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$1 $(date)" >> logs/archiveii_status.txt; }
until grep -qE "scores exit|FAILED|not started" logs/bpnew_status.txt 2>/dev/null; do sleep 60; done
read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then st "GPU busy (util=$util mem=$mem), not started"; exit 1; fi
# smoke test on the smallest fold (telomerase): tiny training, 3 sequences
$PY code/train_ufold_real.py --epochs 1 --max_steps 5 --val_n 3 --train_pickle AII_telomerase_train.cPickle \
    --val_pickle AII_telomerase_valid.cPickle --out_name ufold_AII_smoke > logs/aii_smoke_train.log 2>&1 || { st "smoke train FAILED"; exit 1; }
$PY code/predict_pairs.py --model models/ufold_AII_smoke/best.pt --datasets AII_telomerase_test --max_seqs 3 > logs/aii_smoke_predict.log 2>&1 || { st "smoke predict FAILED"; exit 1; }
rm -rf models/ufold_AII_smoke results/hfold/pred_AII_telomerase_test.json
st "smoke ok"
for F in telomerase 23s grp1 16s RNaseP tmRNA tRNA srp 5s; do
  V=AII_${F}_valid; T=AII_${F}_test; M=models/ufold_AII_${F}/best.pt
  if [ ! -f models/ufold_AII_${F}/train_log.json ] || ! grep -q '"epoch": 29' models/ufold_AII_${F}/train_log.json; then
    $PY code/train_ufold_real.py --train_pickle AII_${F}_train.cPickle --val_pickle AII_${F}_valid.cPickle --out_name ufold_AII_${F} > logs/aii_${F}_train.log 2>&1 || { st "$F train FAILED"; continue; }
  fi
  st "$F trained"
  OMP_NUM_THREADS=4 $PY code/predict_pairs.py --model $M --datasets $V $T > logs/aii_${F}_predict.log 2>&1 || { st "$F predict FAILED"; continue; }
  CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py $V > /dev/null 2>&1 && CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py $T > logs/aii_${F}_prep.log 2>&1 || { st "$F vienna FAILED"; continue; }
  OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py --model $M --val $V --datasets $V $T --out_prefix pred_scored2_AII > logs/aii_${F}_score.log 2>&1 || { st "$F scores FAILED"; continue; }
  CUDA_VISIBLE_DEVICES= nice -n 5 $PY code/soft_constraints.py --prefix pred_scored2_AII --val $V --tests $T --tag _AII_${F} > logs/aii_${F}_soft.log 2>&1 || { st "$F soft FAILED"; continue; }
  CUDA_VISIBLE_DEVICES= nice -n 5 $PY code/cparty_on_core.py --prefix pred_scored2_AII --val $V --tests $T --tag _AII_${F} > logs/aii_${F}_cparty.log 2>&1 || { st "$F cparty FAILED"; continue; }
  CUDA_VISIBLE_DEVICES= nice -n 5 $PY code/cparty_baselines.py --prefix pred_scored2_AII --tests $T --tag _AII_${F} > logs/aii_${F}_baselines.log 2>&1 || { st "$F baselines FAILED"; continue; }
  st "$F DONE"
done
st "ALL DONE"
