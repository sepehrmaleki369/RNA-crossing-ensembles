#!/bin/bash
# Same rule as wait_for_free_gpu.sh (GPU util < 10 % and < 4 GB used for 10 consecutive minutes),
# then runs the script given as the first argument. Log: logs/gpu_watch_then.txt
cd "$(dirname "$0")/.."
ok=0
while [ $ok -lt 10 ]; do
  read util mem <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ',')"
  if [ "$util" -lt 10 ] && [ "$mem" -lt 4000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date +%F' '%T) util=$util% mem=${mem}MiB free_minutes=$ok waiting_to_run=$1" > logs/gpu_watch_then.txt
  sleep 60
done
echo "GPU free for 10 min, starting $1 $(date)" >> logs/gpu_watch_history.txt
"$1"
