#!/bin/bash
# After the first gate run and the VL1 scoring: rerun gating with k chosen on PDB VL1 (CPU only).
cd "$(dirname "$0")/.."
until grep -q "^exit" logs/gate_soft.log 2>/dev/null && grep -q "^exit" logs/score_vl1_2c.log 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES= nice -n 5 .conda-env/bin/python code/gate_soft.py --k_on PDB_VL1 --tag _kVL1 > logs/gate_soft_kVL1.log 2>&1
echo "exit $?" >> logs/gate_soft_kVL1.log
