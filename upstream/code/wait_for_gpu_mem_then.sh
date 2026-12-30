#!/bin/bash
# Start $1 as soon as the GPU memory is released (another user's ollama model held 23.5 GB on
# 2026-12-23). Trigger: < 4000 MiB used for 6 consecutive 30 s samples (3 min), which is what an
# ollama unload looks like; the old rule also demanded < 10 % utilisation and so never fired.
# Logs: logs/gpu_watch_mem.txt (current state), logs/gpu_watch_history.txt (when it fires).
cd "$(dirname "$0")/.."
ok=0
while [ $ok -lt 6 ]; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  if [ "$mem" -lt 4000 ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date +%F' '%T) mem=${mem}MiB util=${util}% free_samples=$ok/6 waiting_to_run=$1" > logs/gpu_watch_mem.txt
  sleep 30
done
echo "GPU memory released, starting $1 $(date)" >> logs/gpu_watch_history.txt
"$1"
