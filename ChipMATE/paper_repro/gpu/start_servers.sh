#!/usr/bin/env bash
# Serve the Verilog agent on :8001 and the Python agent on :8002, both on GPU 0.
# One GPU each:  GPU_P=1 GPU_UTIL=0.90 bash start_servers.sh   (GPU_V and GPU_P are GPU numbers, default 0)
# Usage:  bash start_servers.sh [4B|9B]     Stop both:  bash start_servers.sh stop
# Memory share per server: GPU_UTIL_V and GPU_UTIL_P (default 0.45 each; together at most about 0.92). Give P more if its
# requests queue while V has free cache: calibrate.py status shows both.
# Logs: logs/vllm_V.log and logs/vllm_P.log in the repo root.
set -euo pipefail
SIZE=${1:-4B}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
VENV=${VENV:-$HOME/venv}
LOGS=$ROOT/logs
mkdir -p "$LOGS"

if [ "$SIZE" = stop ]; then
  pkill -f "vllm serve core12345/ChipMATE" && echo "stopped" || echo "no servers running"
  exit 0
fi
case $SIZE in 4B|9B) ;; *) echo "size must be 4B, 9B or stop"; exit 1 ;; esac
if pgrep -f "vllm serve core12345/ChipMATE" >/dev/null; then
  echo "servers already running; run 'bash $0 stop' first to switch size"; exit 1
fi

wait_ready() {  # port pid logfile
  for _ in $(seq 1 180); do
    curl -sf "localhost:$1/v1/models" >/dev/null && { echo "  :$1 ready"; return 0; }
    kill -0 "$2" 2>/dev/null || { echo "ERROR: server for :$1 exited. Last log lines:"; tail -30 "$3"; exit 1; }
    sleep 5
  done
  echo "ERROR: :$1 not ready after 15 min. Last log lines:"; tail -30 "$3"; exit 1
}

# One at a time: two servers measuring free GPU memory at the same moment can both over-allocate.
for pair in "V 8001" "P 8002"; do
  set -- $pair
  util=GPU_UTIL_$1 gpu=GPU_$1
  echo "starting ChipMATE-$1-$SIZE on :$2, GPU ${!gpu:-0}"
  CUDA_VISIBLE_DEVICES=${!gpu:-0} HF_HUB_OFFLINE=1 nohup "$VENV/bin/vllm" serve "core12345/ChipMATE-$1-$SIZE" --port "$2" \
    --max-model-len "${MAX_MODEL_LEN:-16384}" --dtype bfloat16 \
    --gpu-memory-utilization "${!util:-${GPU_UTIL:-0.45}}" ${EXTRA_VLLM_ARGS:-} >"$LOGS/vllm_$1.log" 2>&1 &
  wait_ready "$2" $! "$LOGS/vllm_$1.log"
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "Both agents are up. Next: bash ChipMATE/paper_repro/gpu/smoke_test.sh $SIZE"
