#!/bin/bash
# Deep ensemble for ArchiveII leave-one-family-out: per family F, train UFold seeds 1 and 2 on the same
# fold data as seed 0 (two trainings at a time), then record every member's structures (ens_struct_gpu.py).
# Started by wait_for_free_gpu_then.sh, so it only begins when the GPU is free. Status: logs/aii_ens_status.txt
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$1 $(date)" >> logs/aii_ens_status.txt; }
train() {  # family seed
  local F=$1 S=$2 O=ufold_AII_$1_seed$2
  if [ -f models/$O/train_log.json ] && grep -q '"epoch": 29' models/$O/train_log.json; then st "$O already trained"; return 0; fi
  $PY code/train_ufold_real.py --seed $S --train_pickle AII_${F}_train.cPickle --val_pickle AII_${F}_valid.cPickle \
      --out_name $O > logs/aii_${F}_train_seed$S.log 2>&1 && st "$O trained" || st "$O train FAILED"
}
for F in telomerase 23s grp1 16s RNaseP tmRNA tRNA srp 5s; do
  OMP_NUM_THREADS=4 train $F 1 &
  OMP_NUM_THREADS=4 train $F 2 &
  wait
done
OMP_NUM_THREADS=4 $PY code/ens_struct_gpu.py > logs/aii_ens_struct.log 2>&1 && st "ensemble structures done" || st "ensemble structures FAILED"
CUDA_VISIBLE_DEVICES= $PY code/add_ens_features.py > logs/aii_ens_features.log 2>&1 && st "ensemble features done" || st "ensemble features FAILED"
CUDA_VISIBLE_DEVICES= $PY code/lofo_unc_ablation.py > logs/unc_ablation_ens.txt 2>&1 && CUDA_VISIBLE_DEVICES= $PY code/lofo_unc_ablation.py --with_contrafold > logs/unc_ablation_ens_cf.txt 2>&1 && st "ablation with ensemble done" || st "ablation FAILED"
st "ALL DONE"
