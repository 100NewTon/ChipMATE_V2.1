#!/usr/bin/env bash
# Short real run before the full queue: 16 VerilogEval problems x 2 samples = 32 jobs, all at once.
# Prints whether anything is broken and estimates the full queue's time and cost.
# Then 16 jobs with the full-system settings (vote, second round, library cards, repair records) as a code check.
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

# Full-system check: the vote, second round and memory paths call the real models, which the fake-backend tests can't.
MEM=$ROOT/data/memory_src
for f in library repair_records; do [ -f "$MEM/$f.jsonl" ] || gunzip -k "$MEM/$f.jsonl.gz"; done
NEW=$OUT/full
mkdir -p "$NEW"
INPUT=$OUT/input.jsonl OUT_DIR=$NEW N_SAMPLES=1 PARALLEL=$PAR N_INNER=6 MAX_TURNS=2 \
  CHIPMATE_VOTE=1 CHIPMATE_RETRY_FRESH=1 CHIPMATE_MEMORY=library_verified CHIPMATE_LIBRARY=$MEM/library.jsonl \
  CHIPMATE_LIB_MIN_SCORE=63.6 CHIPMATE_RETRY_MEMORY=repairs CHIPMATE_REPAIRS=$MEM/repair_records.jsonl \
  V_MODEL=core12345/ChipMATE-V-$SIZE P_MODEL=core12345/ChipMATE-P-$SIZE \
  "$PY" "$CM/paper_repro/vev2/vev2_framework.py" 2> >(tee "$NEW/stderr.log" >&2) | tee "$NEW/summary.txt"
"$PY" "$CM/paper_repro/run_stats.py" "$NEW"
