#!/usr/bin/env bash
# BPfold baseline. Weights are public (GitHub release v0.2, model_predict.tar.gz) and already fetched to
# external/bpfold/model_predict by setup; this just runs the comparison.
set -u
cd "$(dirname "$0")/.." || exit 1
R=$(pwd); PY=$R/.conda-env/bin/python
st() { echo "$(date '+%F %T') $*" | tee -a "$R/logs/bpfold_status.txt"; }
CK=$R/external/bpfold/model_predict
[ -d "$CK" ] || { st "checkpoints missing at $CK -- fetch model_predict.tar.gz from the v0.2 release"; exit 1; }
$PY -c "import BPfold" 2>/dev/null || { st "BPfold not importable; pip install bpfold pyyaml einops munch"; exit 1; }
st "running BPfold baseline on TS0 and bpnew"
$PY code/bpfold_baseline.py TS0 bpnew --ckpt "$CK" --gpu 0 > "$R/logs/bpfold_baseline.log" 2>&1 \
    || { st "bpfold_baseline.py FAILED (see logs/bpfold_baseline.log)"; exit 1; }
st "DONE"
