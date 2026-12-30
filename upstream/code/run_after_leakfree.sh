#!/usr/bin/env bash
# Everything that has to wait for run_leakfree_aii.sh to finish.
#
# Why it waits: the leak-free driver moves the canonical lofo_tools_<fam>.json aside while it rebuilds
# per-fold features, so any ArchiveII analysis started meanwhile either fails or silently mixes feature
# sets. It restores the canonical files when it finishes. This script blocks until that has happened,
# then runs the ArchiveII analyses twice -- canonical and leak-free -- so the two are directly comparable,
# and finally the GPU work that was queued behind it.
#
# Logs go to logs/after_leakfree/.
set -u
failures=0
cd "$(dirname "$0")/.." || exit 1
R=$(pwd)
PY=$R/.conda-env/bin/python
A=$R/results/analysis
LOG=$R/logs/after_leakfree
S=$R/logs/after_leakfree_status.txt
mkdir -p "$LOG"
say() { echo "$(date '+%F %T') $*" | tee -a "$S"; }

FAMS="telomerase 23s grp1 16s RNaseP tmRNA tRNA srp 5s"

# ---------------------------------------------------------------- wait for the rebuild
say "waiting for the leak-free rebuild"
while :; do
    missing=0
    for F in $FAMS; do
        [ -f "$A/leakfree/outer_$F/.done" ] || missing=$((missing + 1))
    done
    running=$(pgrep -f 'run_leakfree_aii\.sh' | head -1)
    if [ "$missing" -eq 0 ] && [ -z "$running" ]; then
        break
    fi
    if [ -z "$running" ]; then say "Rebuild stopped with $missing folds missing"; exit 1; fi
    sleep 120
done
say "rebuild finished, all 9 folds present"

# The driver restores the canonical files at the end; if it died before doing so, restore them here.
if [ ! -f "$A/lofo_tools_5s.json" ] && [ -f "$A/leakfree/_original/analysis/lofo_tools_5s.json" ]; then
    say "canonical files absent -- restoring from leakfree/_original"
    cp "$A"/leakfree/_original/analysis/lofo_tools_*.json "$A"/ 2>/dev/null
    cp "$A"/leakfree/_original/analysis/lofo_ens_*.json "$A"/ 2>/dev/null
fi
for F in $FAMS; do
    if [ ! -f "$A/lofo_tools_$F.json" ]; then
        say "ABORT: canonical lofo_tools_$F.json is still missing; not running anything"
        exit 1
    fi
done
say "canonical files verified"

# ---------------------------------------------------------------- ArchiveII analyses, both modes
# step <name> <output-file> <command...>
step() {
    local name=$1 out=$2; shift 2
    if [ -n "$out" ] && [ -f "$out" ]; then say "skip $name (output exists)"; return 0; fi
    say "START $name"
    if "$@" > "$LOG/$name.log" 2>&1; then
        say "done  $name"
    else
        failures=$((failures + 1)); say "FAILED $name (see $LOG/$name.log) -- continuing"
    fi
}

for mode in canonical leakfree; do
    if [ "$mode" = leakfree ]; then FLAG=--leakfree; SUF=_lf; else FLAG=; SUF=; fi
    # Each analysis writes a distinct _lf output in the second pass.
    run() {                      # run <script-stem> <extra-args...>
        local stem=$1; shift
        local name="${stem}${SUF}"
        say "START $name"
        if $PY "$R/code/$stem.py" $FLAG "$@" > "$LOG/$name.log" 2>&1; then
            say "done  $name"
        else
            failures=$((failures + 1)); say "FAILED $name (see $LOG/$name.log) -- continuing"
        fi
    }
    say "=== ArchiveII analyses, $mode features"
    run lofo_unc_ablation
    run lofo_disagreement_ablation
    run rna_complementarity
    run rna_selector_controls
    run rna_significance
    run rna_selective
    run rna_metrics --aii
    run rna_pseudoknot --aii
done

# ---------------------------------------------------------------- GPU / heavy work queued behind it
say "=== queued GPU and heavy-CPU work"

step pdb_selector "" "$R/code/run_pdb_selector.sh"
step archive_nofam "" "$R/code/run_archive_nofam.sh"
step smith_waterman "$A/homology_sw_bp.json" "$PY" "$R/code/homology_sw.py"
step bpfold_baseline "" "$R/code/run_bpfold.sh"

(( failures == 0 )) || { say "$failures steps failed"; exit 1; }
say "ALL DONE"
