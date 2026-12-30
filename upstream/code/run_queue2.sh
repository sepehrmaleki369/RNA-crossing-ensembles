#!/usr/bin/env bash
# Second queue: everything that depends on the leak-free ArchiveII run having finished.
# Waits for run_after_leakfree.sh to report ALL DONE, then works through the rest.
set -u
failures=0
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); PY=$R/.conda-env/bin/python
S=$R/logs/queue2_status.txt; LOG=$R/logs/queue2; mkdir -p "$LOG"
st() { echo "$(date '+%F %T') $*" | tee -a "$S"; }
run() { local n=$1; shift; st "START $n"; if "$@" > "$LOG/$n.log" 2>&1; then st "done  $n";
        else failures=$((failures + 1)); st "FAILED $n (see $LOG/$n.log) -- continuing"; fi; }

st "waiting for queue 1 (run_after_leakfree.sh)"
while pgrep -f 'run_after_leakfree\.sh' >/dev/null; do
    sleep 30
done
if ! tail -n 1 "$R/logs/after_leakfree_status.txt" | grep -q 'ALL DONE$'; then
    st "queue 1 incomplete"
    exit 1
fi
st "queue 1 finished"

# 1. External sets: Archive-NoFam (the key reviewer request) and the Flamm random-sequence control.
run ext_sets "$R/code/run_ext_selector.sh" EXT_nofam EXT_flamm

# Compute validation distances and use SW explicitly for all three comparisons.
run sw_comparisons "$PY" code/run_sw_comparisons.py --bp

# Homology-aware splits and size controls.
run homology_splits "$R/code/run_homology_splits.sh"

run homology_eval "$PY" code/eval_homology_splits.py
run matched_training "$PY" code/run_matched_homology.py
run matched_eval "$PY" code/eval_homology_splits.py --matched
(( failures == 0 )) || { st "$failures steps failed"; exit 1; }
st "ALL DONE"
