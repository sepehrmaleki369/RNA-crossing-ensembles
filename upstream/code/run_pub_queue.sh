#!/bin/bash
# Publication queue (2026-12-23). Started by wait_for_gpu_mem_then.sh once another user's ollama
# model releases the GPU. Status: logs/pub_queue_status.txt
#
#  1. PDB TS1/TS2 predictions - the only sets here with real pseudoknots (bpRNA labels are ~3 % knotted).
#     Small: ~106 sequences, inference only.
#  2. Leak-free ArchiveII rebuild - recomputes every family's features from model_F for each outer fold
#     F, so nothing that saw F enters the selector tested on F. Nine passes, ~1.5 h each, resumable,
#     with its own smoke test; it restores the canonical fam-fold files when it finishes.
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
st() { echo "$(date +%F' '%T) $1" >> logs/pub_queue_status.txt; }

st "START step 1: pdb predictions"
$PY code/predict_pairs.py --datasets PDB_TS1 PDB_TS2 > logs/pub_pdb_predict.log 2>&1 \
  && st "step 1 pdb predictions done" || st "step 1 pdb predictions FAILED"

st "START step 2: leak-free ArchiveII rebuild"
./code/run_leakfree_aii.sh >> logs/pub_leakfree.log 2>&1 \
  && st "step 2 leak-free rebuild done" || st "step 2 leak-free rebuild FAILED"

st "ALL DONE"
