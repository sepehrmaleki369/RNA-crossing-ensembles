#!/bin/bash
# After ArchiveII: per fold, the uncertainty gate with k fixed at 4 (chosen earlier on PDB VL1), then the summary. CPU only.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
PY=.conda-env/bin/python
until grep -q "ALL DONE" logs/archiveii_status.txt 2>/dev/null; do sleep 120; done
for F in telomerase 23s grp1 16s RNaseP tmRNA tRNA srp 5s; do
  [ -f results/hfold/pred_scored2_AII_AII_${F}_test.json ] || { echo "$F no scores, skipped $(date)" >> logs/archiveii_gate_status.txt; continue; }
  nice -n 5 $PY code/gate_soft.py --prefix pred_scored2_AII --val AII_${F}_valid --tests AII_${F}_test --k_fixed 4 --tag _AII_${F}_k4 > logs/aii_${F}_gate.log 2>&1
  echo "$F gate exit $? $(date)" >> logs/archiveii_gate_status.txt
done
$PY code/summarize_archiveii.py > logs/archiveii_summary.log 2>&1
echo "summary exit $? $(date)" >> logs/archiveii_gate_status.txt
