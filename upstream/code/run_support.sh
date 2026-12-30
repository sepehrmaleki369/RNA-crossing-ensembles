#!/bin/bash
# struct_support.py per family once struct_samples_gpu.py has written that family; then the nested analysis
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
for F in 23s grp1 16s RNaseP tmRNA tRNA srp 5s; do
  until grep -q "^$F " logs/struct_samples.log; do
    grep -qE "Traceback|Error" logs/struct_samples.log && { echo "samples FAILED"; exit 1; }
    sleep 30
  done
  $PY code/struct_support.py $F || { echo "$F support FAILED"; exit 1; }
done
$PY code/lofo_cand_nested.py lofo_support > logs/support_nested.txt 2>&1 && echo "nested done" || echo "nested FAILED"
echo "exit 0"
