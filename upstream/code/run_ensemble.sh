#!/bin/bash
# Deep-ensemble baseline (step 2): train UFold seeds 1-4 (seed 0 = the existing model), score the
# seed-0 pairs by ensemble variance, re-run the folding experiment with the ensemble variant.
# Start with: nohup ./code/wait_for_free_gpu_then.sh ./code/run_ensemble.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.."
for s in 1 2 3 4; do
  if [ -f models/ufold_real_TR0_seed$s/train_log.json ] && grep -q '"epoch": 29' models/ufold_real_TR0_seed$s/train_log.json; then
    echo "seed $s already trained, skipped $(date)" >> logs/ensemble_status.txt; continue
  fi
  .conda-env/bin/python code/train_ufold_real.py --seed $s > logs/train_seed$s.log 2>&1
  echo "training seed $s exit $? $(date)" >> logs/ensemble_status.txt
done
OMP_NUM_THREADS=8 .conda-env/bin/python code/ensemble_pairs.py > logs/ensemble_pairs.log 2>&1
echo "ensemble scoring exit $? $(date)" >> logs/ensemble_status.txt
nice -n 5 .conda-env/bin/python code/hfold_pipeline.py --procs 16 --pred_prefix pred_ens \
  --summary hfold_summary_with_ensemble.json > logs/hfold_ensemble.log 2>&1
echo "hierarchical folding with ensemble exit $? $(date)" >> logs/ensemble_status.txt
touch logs/ENSEMBLE_DONE
