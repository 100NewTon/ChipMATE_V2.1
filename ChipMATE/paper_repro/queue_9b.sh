#!/usr/bin/env bash
# Route A queue for the 9B pair.
# Prerequisite: vLLM serving ChipMATE-V-9B on :8001 and ChipMATE-P-9B on :8002.
# Set N_SAMPLES=5 in the environment before running if budget is tight (paper uses 10).
set -x
cd "$(dirname "$0")"
# Problems run at once. 8 leaves an A100 mostly idle; smoke_test.sh measures with 32.
export PARALLEL=${PARALLEL:-32}
# Python from setup.sh's virtualenv when present.
PATH=${VENV:-$HOME/venv}/bin:$PATH
export V_MODEL=core12345/ChipMATE-V-9B P_MODEL=core12345/ChipMATE-P-9B
RW=../examples/verilogeval_v2_reworded_v2.jsonl
RTLLM=../examples/rtllm_v2.jsonl

# 1. Paper settings, reworded specs (paper: 80.1 / 82.4)
INPUT=$RW OUT_DIR=runs/9b_paper python3 vev2/vev2_framework.py
# 2. RTLLM v2, optional (paper: 75.8 / 77.3)
if [ -f "$RTLLM" ]; then
  INPUT=$RTLLM OUT_DIR=runs/9b_rtllm python3 rtllm/rtllm_framework.py
else
  echo "SKIP RTLLM: $RTLLM not found"
fi
