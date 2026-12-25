#!/usr/bin/env bash
# The published loop (3 pairs, up to 3 turns) on the 32 problems of judge/twins.py, changed and unchanged: the input that
# our setup had in runs/final_changed. Added after the final runs. Rules: plans/changed-loop-2026-12-25.md, fixed before the run.
# That file is not in the repository. Its SHA-256 when this was committed: 49119e29d50557bcbe7a73c6d9019e1dbdd52b84dd1df1499b4a0b7813246bf5
# Machine: two A30 24GB, one model each (Rs 77.76 per hour), instead of the A100 40GB in the rules. No A100 was free on 25 December;
# changed before the run. Models, settings, scoring and the Rs 140 limit are as in the rules.
# Usage (inside tmux, servers up):  RENTED_AT=<epoch seconds when billing started> PRICE=77.76 bash queue_changed_loop.sh
# Safe to re-run: finished samples are kept. After a pause, move RENTED_AT forward by the length of the pause.
set -euo pipefail
trap 'echo "STOPPED at line $LINENO" >&2' ERR
cd "$(dirname "$0")"
: "${RENTED_AT:?epoch seconds when billing started}"
PRICE=${PRICE:-84.24} BUDGET=${BUDGET:-140} N=${N_SAMPLES:-10}
PY=${PY:-$HOME/venv/bin/python}
EV=$PWD/runs/final_evidence
OUT=$(mkdir -p "${OUT:-runs/changed_loop}" && cd "${OUT:-runs/changed_loop}" && pwd)
for v in $(env | grep -o '^CHIPMATE_[A-Z_]*' || true); do unset "$v"; done  # the published loop uses none of our switches

echo "== preflight"
(cd runs && shasum -a 256 -c --quiet final_evidence/MANIFEST.sha256)
echo "problems, testbenches and our setup's samples are the files of 24 December"
# REHEARSE=n: only the first n problems, no model check (tests/rehearse_changed_loop.py).
for kind in twin orig; do
  grep -m "${REHEARSE:-32}" "__$kind\"" "$EV/changed.jsonl" >"$OUT/$kind.jsonl"
  [ "$(wc -l <"$OUT/$kind.jsonl")" -eq "${REHEARSE:-32}" ]
done
if [ -z "${REHEARSE:-}" ]; then
  for m in V:7fbb17249a49d109787bbc024a7a21b83302a1c2 P:cf59695163ad3e4b63bcc6c4eaa91b05fedc4a2e; do
    got=$(ls "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--core12345--ChipMATE-${m%%:*}-4B/snapshots")
    [ "$got" = "${m#*:}" ] || { echo "wrong model revision for ${m%%:*}: $got"; exit 1; }
    echo "model ${m%%:*} $got"
  done
fi
{ date -u; git rev-parse HEAD; git status --porcelain -- ..; "$PY" -m pip freeze; iverilog -V 2>&1 | head -1 || true
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; } >"$OUT/environment_$(date +%s).txt" 2>&1

left() { awk -v a="$RENTED_AT" -v b="$(date +%s)" -v p="$PRICE" -v m="$BUDGET" 'BEGIN{s = int(m/p*3600 - (b-a)); print (s > 0 ? s : 0)}'; }
S=$OUT/samples.jsonl
touch "$S"
# A run killed while it saved leaves half a line, which would count as a finished sample. Drop it.
trim() { if [ -n "$(tail -c1 "$S")" ]; then sed '$d' "$S" >"$S.tmp" && mv "$S.tmp" "$S"; fi; }
trim
for kind in twin orig; do  # the changed versions first: they answer the main question
  want=$((${REHEARSE:-32} * N))
  have() { grep -c "\"task_id\": \"[^\"]*__$kind\"" "$S" || true; }
  echo "$(date -u +%FT%TZ) start $kind n=$N N_INNER=3 MAX_TURNS=3" | tee -a "$OUT/stages.txt"
  for _ in 1 2 3; do  # failed calls are not saved, so repeat until every sample is there
    sec=$(left)
    [ "$sec" -gt 0 ] && [ "$(have)" -lt "$want" ] || break
    timeout "$sec" env INPUT="$OUT/$kind.jsonl" OUT_DIR="$OUT" VEV2_TESTS="$EV/changed_tests" N_SAMPLES="$N" PARALLEL="${PARALLEL:-48}" \
      N_INNER=3 MAX_TURNS=3 TEMPERATURE=1.0 NUM_VERIFY_TESTS=1000 "$PY" vev2/vev2_framework.py >>"$OUT/log.txt" 2>&1 || true
    trim
  done
  echo "$(date -u +%FT%TZ) end   $kind: $(have) of $want samples" | tee -a "$OUT/stages.txt"
done
cp ../../logs/vllm_*.log ../../env_versions.txt ../../grader_check.txt "$OUT/" 2>/dev/null || true
(cd "$OUT" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 shasum -a 256 >MANIFEST.sha256)
echo "DONE. Copy $OUT to the Mac, check MANIFEST.sha256 there, then destroy the instance."
