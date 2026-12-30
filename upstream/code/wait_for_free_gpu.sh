#!/bin/bash
# Start the pilot only when the shared GPU is free: utilisation < 10 % and < 4 GB in use
# (i.e. no other job, and the ollama model unloaded), sustained for 10 consecutive minutes.
cd "$(dirname "$0")/.."
ok=0
while [ $ok -lt 10 ]; do
  read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
  if [ "$util" -lt 10 ] && [ "$mem" -lt 4000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date +%F' '%T) util=$util% mem=${mem}MiB free_minutes=$ok" > logs/gpu_watch.txt
  sleep 60
done
echo "GPU free for 10 min, starting pilot $(date)" >> logs/gpu_watch_history.txt
./code/run_eval_and_check.sh
