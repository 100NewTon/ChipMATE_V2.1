#!/usr/bin/env bash
# Short real run before the full queue: 16 VerilogEval problems x 2 samples = 32 jobs, all at once.
# Prints whether anything is broken and estimates the full queue's time and cost.
# Then 16 jobs with the new settings (vote + compile repair) against the real servers, as a code check.
# Usage:  PRICE_PER_HOUR=<your hourly price> bash smoke_test.sh [4B|9B]   (servers must be running)
set -euo pipefail
SIZE=${1:-4B}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
CM=$ROOT/ChipMATE
PY=${VENV:-$HOME/venv}/bin/python
PAR=${PARALLEL:-32}
OUT=$CM/paper_repro/runs/smoke_${SIZE}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"

# Every 10th problem, so both easy and hard ones are in.
"$PY" -c "import sys; ls = open(sys.argv[1]).readlines(); sys.stdout.write(''.join(ls[::10]))" \
  "$CM/examples/verilogeval_v2_reworded_v2.jsonl" >"$OUT/input.jsonl"

start=$(date +%s)
INPUT=$OUT/input.jsonl OUT_DIR=$OUT N_SAMPLES=2 PARALLEL=$PAR \
  V_MODEL=core12345/ChipMATE-V-$SIZE P_MODEL=core12345/ChipMATE-P-$SIZE \
  "$PY" "$CM/paper_repro/vev2/vev2_framework.py" 2> >(tee "$OUT/stderr.log" >&2) | tee "$OUT/summary.txt"
elapsed=$(( $(date +%s) - start ))

"$PY" "$CM/paper_repro/run_stats.py" "$OUT" --elapsed "$elapsed" --parallel "$PAR" --price "${PRICE_PER_HOUR:-0}"

# New-settings check: the vote, repair and lint paths call the real models, which the fake-backend tests can't.
NEW=$OUT/vote_repair
mkdir -p "$NEW"
INPUT=$OUT/input.jsonl OUT_DIR=$NEW N_SAMPLES=1 PARALLEL=$PAR N_INNER=6 MAX_TURNS=1 \
  CHIPMATE_VOTE=1 CHIPMATE_COMPILE_REPAIR=1 CHIPMATE_LINT=1 CHIPMATE_LINT_PICK=1 \
  V_MODEL=core12345/ChipMATE-V-$SIZE P_MODEL=core12345/ChipMATE-P-$SIZE \
  "$PY" "$CM/paper_repro/vev2/vev2_framework.py" 2> >(tee "$NEW/stderr.log" >&2) | tee "$NEW/summary.txt"
"$PY" "$CM/paper_repro/run_stats.py" "$NEW"
