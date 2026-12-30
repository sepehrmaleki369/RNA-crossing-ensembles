#!/bin/bash
# Leak-free ArchiveII leave-one-family-out rebuild (queued 2026-12-23).
#
# The problem: for held-out family F the selector trains on lofo_tools_<H>.json for H != F, and those
# features were produced by model_H -- which WAS trained on family F. So family F influenced the
# selector that is then tested on F.
#
# The fix, with no retraining: for outer fold F, recompute the features of EVERY family using model_F,
# the only model that never saw F. Nine passes over all 3,865 ArchiveII sequences.
#
# Canonical per-family files are overwritten by each pass, so they are backed up first and restored at
# the end; each pass's output is moved to results/analysis/leakfree/outer_<F>/.
# Resumable: a fold whose last file already exists is skipped. Status: logs/leakfree_status.txt
set -u
cd "$(dirname "$0")/.."
PY=.conda-env/bin/python
FAMS="telomerase 23s grp1 16s RNaseP tmRNA tRNA srp 5s"
LF=results/analysis/leakfree
BK=results/analysis/leakfree/_original
st() { echo "$(date +%F' '%T) $1" >> logs/leakfree_status.txt; }

mkdir -p "$LF" "$BK/analysis" "$BK/hfold" logs

# ---------------------------------------------------------------- back up the canonical fam-fold files
if [ ! -f "$BK/.done" ]; then
  for H in $FAMS; do
    cp -n results/analysis/lofo_tools_$H.json        "$BK/analysis/" 2>/dev/null
    cp -n results/analysis/lofo_ens_$H.json          "$BK/analysis/" 2>/dev/null
    cp -n results/analysis/struct_samples_$H.json    "$BK/analysis/" 2>/dev/null
    cp -n results/analysis/struct_samples_ens_$H.json "$BK/analysis/" 2>/dev/null
    cp -n results/analysis/soft_constraints_AII_$H.json "$BK/analysis/" 2>/dev/null
    for S in valid test; do
      cp -n results/hfold/pred_AII_${H}_$S.json          "$BK/hfold/" 2>/dev/null
      cp -n results/hfold/pred_scored_AII_${H}_$S.json   "$BK/hfold/" 2>/dev/null
      cp -n results/hfold/pred_scored2_AII_${H}_$S.json  "$BK/hfold/" 2>/dev/null
    done
  done
  touch "$BK/.done"; st "backed up canonical fam-fold files to $BK"
fi

restore() {
  cp -f "$BK"/analysis/*.json results/analysis/ 2>/dev/null
  cp -f "$BK"/hfold/*.json    results/hfold/    2>/dev/null
  st "restored canonical fam-fold files"
}
trap 'st "INTERRUPTED"; restore; exit 1' INT TERM

# ---------------------------------------------------------------- one pass: features for $2.. using model $1
pass() {
  local M=$1; shift
  for H in "$@"; do
    local V=AII_${H}_valid T=AII_${H}_test MP=models/ufold_AII_${M}/best.pt
    OMP_NUM_THREADS=4 $PY code/predict_pairs.py --model $MP --datasets $V $T \
        >> logs/leakfree_${M}.log 2>&1 || { st "outer $M / $H predict FAILED"; return 1; }
    CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py $V >> logs/leakfree_${M}.log 2>&1 \
      && CUDA_VISIBLE_DEVICES= $PY code/prep_vl1.py $T >> logs/leakfree_${M}.log 2>&1 \
      || { st "outer $M / $H vienna FAILED"; return 1; }
    OMP_NUM_THREADS=4 $PY code/score_pairs_v2.py --model $MP --val $V --datasets $V $T \
        --out_prefix pred_scored2_AII >> logs/leakfree_${M}.log 2>&1 || { st "outer $M / $H score FAILED"; return 1; }
    CUDA_VISIBLE_DEVICES= nice -n 5 $PY code/soft_constraints.py --prefix pred_scored2_AII --val $V \
        --tests $T --tag _AII_${H} >> logs/leakfree_${M}.log 2>&1 || { st "outer $M / $H soft FAILED"; return 1; }
  done
  OMP_NUM_THREADS=4 $PY code/struct_samples_gpu.py $@ --model_fam $M \
      >> logs/leakfree_${M}.log 2>&1 || { st "outer $M samples FAILED"; return 1; }
  OMP_NUM_THREADS=4 $PY code/ens_struct_gpu.py $@ --model_fam=$M \
      >> logs/leakfree_${M}.log 2>&1 || { st "outer $M ensemble FAILED"; return 1; }
  CUDA_VISIBLE_DEVICES= $PY code/lofo_tools.py $@ \
      >> logs/leakfree_${M}.log 2>&1 || { st "outer $M lofo_tools FAILED"; return 1; }
  CUDA_VISIBLE_DEVICES= $PY code/add_ens_features.py $@ \
      >> logs/leakfree_${M}.log 2>&1 || { st "outer $M add_ens FAILED"; return 1; }
  return 0
}

# ---------------------------------------------------------------- smoke test on the two smallest families
if [ ! -f "$LF/.smoke_ok" ]; then
  st "smoke test: outer 23s, families 23s (15 seqs) + telomerase (35 seqs)"
  if pass 23s 23s telomerase && [ -s results/analysis/lofo_tools_telomerase.json ] \
     && [ -s results/analysis/lofo_ens_telomerase.json ]; then
    touch "$LF/.smoke_ok"; st "smoke ok"
  else
    st "SMOKE FAILED - stopping before the long run"; restore; exit 1
  fi
fi

# ---------------------------------------------------------------- the nine outer folds
for F in $FAMS; do
  D=$LF/outer_$F
  if [ -f "$D/.done" ]; then st "outer $F already done, skipped"; continue; fi
  mkdir -p "$D"; st "outer $F START (features for all 9 families from model_$F)"
  if pass $F $FAMS; then
    for H in $FAMS; do
      mv -f results/analysis/lofo_tools_$H.json "$D/" 2>/dev/null
      mv -f results/analysis/lofo_ens_$H.json   "$D/" 2>/dev/null
    done
    touch "$D/.done"; st "outer $F DONE"
  else
    st "outer $F FAILED, continuing with the next fold"
  fi
done

restore
st "ALL DONE"
