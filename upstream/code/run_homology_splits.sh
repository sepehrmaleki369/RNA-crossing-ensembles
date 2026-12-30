#!/usr/bin/env bash
# Homology-aware cross-validation (Bugnon et al., bioRxiv doi 10.64898/2026.06.28.735057).
#
# Their splits ship as CSVs and their ArchiveII ids match ours (3864/3865 overlap, verified). Two designs:
#   hl-fold   9 folds grouped so no test sequence has a homolog in training (~2071 training seqs each)
#   sim-fold  6 similarity ceilings (sim40..sim90); one fold per level here, not all 10, to keep this to
#             hours instead of days. Raise FOLDS_PER_SIM if the trend needs more points.
# 15 UFold retrainings in total, roughly 5 GPU-hours.
#
# This is the one experiment that measures accuracy AGAINST homology distance directly, which is exactly
# the axis Szikszai/Mathews argue deep models fail on.
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); PY=$R/.conda-env/bin/python
X=$R/external/xvalRNAfolding/data/archiveII
S=$R/logs/homology_splits_status.txt; LOG=$R/logs/homology; mkdir -p "$LOG"
st() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
EPOCHS=${EPOCHS:-30}
FOLDS_PER_SIM=${FOLDS_PER_SIM:-1}

[ -d "$X" ] || { st "xvalRNAfolding splits not found at $X"; exit 1; }

# Build the per-fold pickles once; skips any that already exist.
st "building split pickles"
$PY code/build_homology_pickles.py --folds_per_sim "$FOLDS_PER_SIM" > "$LOG/build.log" 2>&1 \
    || { st "build_homology_pickles.py FAILED (see $LOG/build.log)"; exit 1; }

for pk in code/UFold/data/hom_*_train.cPickle; do
    [ -e "$pk" ] || { st "no split pickles were built"; exit 1; }
    TAG=$(basename "$pk" _train.cPickle); TAG=${TAG#hom_}
    OUT=models/ufold_hom_$TAG
    if [ -f "$OUT/best.pt" ]; then st "skip $TAG (model exists)"; continue; fi
    st "training $TAG"
    OMP_NUM_THREADS=4 $PY code/train_ufold_real.py --epochs "$EPOCHS" \
        --train_pickle "hom_${TAG}_train.cPickle" --val_pickle "hom_${TAG}_valid.cPickle" \
        --out_name "ufold_hom_$TAG" > "$LOG/train_$TAG.log" 2>&1 \
        || { st "training $TAG FAILED (see $LOG/train_$TAG.log)"; continue; }
    st "trained $TAG"
done
st "ALL TRAININGS DONE -- evaluate with code/eval_homology_splits.py"
