#!/bin/bash
# Stronger perturbations for structure-level uncertainty: GPU samples -> support -> nested analysis, per level
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
for lv in "0.5 0.2" "1.0 0.3"; do
  set -- $lv; T=_s$1
  read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ",")"
  if [ "$util" -ge 10 ] || [ "$mem" -ge 4000 ]; then echo "GPU busy (util=$util mem=$mem), $T not started FAILED"; exit 1; fi
  OMP_NUM_THREADS=4 $PY code/struct_samples_gpu.py --sigma $1 --p $2 --tag $T > logs/struct_samples$T.log 2>&1 || { echo "$T samples FAILED"; exit 1; }
  echo "$T samples done"
  $PY code/struct_support.py --tag=$T > logs/support$T.log 2>&1 || { echo "$T support FAILED"; exit 1; }
  echo "$T support done"
  $PY code/lofo_cand_nested.py lofo_support$T > logs/support_nested$T.txt 2>&1 || { echo "$T nested FAILED"; exit 1; }
  echo "$T nested done"
done
echo "sweep done"
