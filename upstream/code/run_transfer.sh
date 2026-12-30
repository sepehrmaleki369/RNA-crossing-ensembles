#!/usr/bin/env bash
# Pair calibration is fitted on VL0 once for the whole batch. Keep the original VL0 and reports.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.conda-env/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tag=$1
shift
members=(models/ufold_real_TR0_seed{0..4}/best.pt)
prefix="pred_transfer_${tag}"
for ds in "$@"; do
    if [[ ! -s "results/hfold/pred_$ds.json" || "data_raw/ext/$ds.json" -nt "results/hfold/pred_$ds.json" ]]; then
        "$py" code/predict_pairs.py --model "${members[0]}" --datasets "$ds"
    fi
    "$py" code/prep_vl1.py "$ds"
done
"$py" code/score_pairs_v2.py --datasets VL0 "$@" --val VL0 --model "${members[0]}" \
    --ens_models "${members[@]}" --out_prefix "$prefix"
for ds in "$@"; do
    mv "results/hfold/${prefix}_$ds.json" "results/hfold/pred_scored2e_$ds.json"
done
"$py" code/struct_samples_bp_gpu.py "$@"
# lofo_tools applies the original VL0 beta and computes ensemble features directly in bp mode.
CUDA_VISIBLE_DEVICES="" "$py" code/lofo_tools.py --bp "$@"
CUDA_VISIBLE_DEVICES="" "$py" code/eval_transfer.py "$@"
CUDA_VISIBLE_DEVICES="" "$py" code/soft_constraints.py --prefix pred_scored2e --val VL0 --tag "_$tag" --tests "$@"
echo "Completed $tag"
