#!/usr/bin/env bash
# Final runs for the paper. Questions, rules and budget: plans/final-runs-2026-12-24.md, fixed before the runs.
# That file is not in the repository. Its SHA-256 when this was committed: e2b7de0f6a3507950ed2f58e77bcd42db70d5cebbe131668140088261a869d58
# Arms that get compared run at the same time on the same servers, because the same setup differed by 2-4 points between sessions.
# Usage (inside tmux, servers up):  RENTED_AT=<epoch seconds when billing started> PRICE=84.24 bash queue_final.sh
# Safe to re-run: finished samples are kept. The stages are ordered so that stopping early still leaves every comparison.
set -euo pipefail
cd "$(dirname "$0")"
: "${RENTED_AT:?epoch seconds when billing started}"
PRICE=${PRICE:-84.24} BUDGET=${BUDGET:-780}
PY=${PY:-$HOME/venv/bin/python}
RUNS=$(mkdir -p "${RUNS:-runs}" && cd "${RUNS:-runs}" && pwd)
OG=${OG:-$PWD/../examples/verilogeval_v2.jsonl}
RW=${RW:-$PWD/../examples/verilogeval_v2_reworded_v2.jsonl}
MEM=$PWD/../../data/memory_src
EV=$RUNS/final_evidence
CARDS=$EV/cards57.jsonl
mkdir -p "$EV"
# REHEARSE=n: only the first n problems of each generated list, no model check (tests/rehearse_final.py).
export CHIPMATE_LIBRARY=$MEM/library.jsonl
unset CHIPMATE_TOP_K CHIPMATE_MEMORY CHIPMATE_RETRY_MEMORY CHIPMATE_LINT CHIPMATE_LINT_PICK CHIPMATE_COMPILE_REPAIR CHIPMATE_NO_BACKTRACK CHIPMATE_MAX_TOKENS
export TEMPERATURE=1.0 NUM_VERIFY_TESTS=1000

echo "== preflight"
[ -f "$CHIPMATE_LIBRARY" ] || gunzip -k "$CHIPMATE_LIBRARY.gz"
"$PY" - "$OG" "$RW" "$EV" "${REHEARSE:-}" <<'P' | tee "$EV/preflight.txt"
import glob, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
og, rw, ev, rehearse = sys.argv[1:5]
n = int(rehearse) if rehearse else None
sys.path[:0] = ['..', '.', 'memory_src', 'judge']
import twins
from chipmate.cross_verify import behaviour_vote
from chipmate.memory import Library
from official_tb import score_rtllm
VEV2_TESTS = os.environ.get('VEV2_TESTS', '../../data/verilog-eval/dataset_spec-to-rtl')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
specs = [json.loads(l) for l in open(og)]
nv = lambda t, k: open(f'{VEV2_TESTS}/{t}_{k}').read().strip()
assert all(p['question'].strip() == nv(p['task_id'], 'prompt.txt') and p['ref_sv'].strip() == nv(p['task_id'], 'ref.sv') for p in specs)
print(f'{len(specs)} original specs and references are identical to the VerilogEval v2 files')
lib = Library(os.environ['CHIPMATE_LIBRARY'], tiers=('verified',))
shown = [l for l in open(rw) if lib.block(json.loads(l)['question'], 63.6, 1500)]
open(f'{ev}/cards57.jsonl', 'w').writelines(shown[:n])
print(f'{len(shown)} reworded problems get a card')
changed = twins.pipeline(rw, ev, n)
print(f'{changed} changed and unchanged problems; each testbench tells the old design from the new one')
# RTLLM problems a correct answer can pass: the reference passes its own testbench, and our vote can simulate it.
def usable(line):
    p = json.loads(line)
    return (score_rtllm(p['ref_sv'], p['module_name'], p['testbench'], p.get('tb_files')) == 'pass'
            and behaviour_vote(p['ref_sv'], [p['ref_sv']], [], num_tests=100) is not None)
rtllm = open('../examples/rtllm_v2.jsonl').readlines()
with ThreadPoolExecutor(8) as pool:
    keep = [l for l, ok in zip(rtllm, pool.map(usable, rtllm)) if ok]
open(f'{ev}/rtllm44.jsonl', 'w').writelines(keep[:n])
print(f'{len(keep)} RTLLM problems are used; left out:', *(json.loads(l)['task_id'] for l in rtllm if l not in keep))
for p in (og, rw, *(f'{ev}/{f}.jsonl' for f in ('cards57', 'changed', 'rtllm44')), os.environ['CHIPMATE_LIBRARY']):
    print(sha(p), os.path.basename(p))
assert (len(shown), len(keep)) == (57, 44)
if not n:  # the model revisions every earlier run used (the only ones since 2026-05-12)
    assert len(specs) == 156 and changed == 64
    hub = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'hub')
    for a, rev in (('V', '7fbb17249a49d109787bbc024a7a21b83302a1c2'), ('P', 'cf59695163ad3e4b63bcc6c4eaa91b05fedc4a2e')):
        got = [os.path.basename(p) for p in glob.glob(f'{hub}/models--core12345--ChipMATE-{a}-4B/snapshots/*')]
        assert got == [rev], (a, got)
        print('model', a, rev)
P
{ date -u; git rev-parse HEAD; git status --porcelain -- ..; "$PY" -m pip freeze; iverilog -V 2>&1 | head -1 || true
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; } >"$EV/environment_$(date +%s).txt" 2>&1

spent() { awk -v a="$RENTED_AT" -v b="$(date +%s)" -v p="$PRICE" 'BEGIN{printf "%d", (b-a)/3600*p}'; }

# Seconds until the budget is used up. Every run is cut off there; finished samples are kept.
left() { awk -v a="$RENTED_AT" -v b="$(date +%s)" -v p="$PRICE" -v m="$BUDGET" 'BEGIN{s = int(m/p*3600 - (b-a)); print (s > 0 ? s : 0)}'; }

# A run killed while it saved leaves half a line, which would count as a finished sample. Drop it.
trim() { if [ -n "$(tail -c1 "$1" 2>/dev/null)" ]; then sed '$d' "$1" >"$1.tmp" && mv "$1.tmp" "$1"; fi; }

# arm NAME INPUT PARALLEL SAMPLES [ENV=VALUE ...]: repeat until every sample is saved (failed calls are not saved).
arm() {
  local out=$RUNS/$1 input=$2 par=$3 n=$4 want sec fw=vev2/vev2_framework.py
  case $1 in final_rtllm_*) fw=rtllm/rtllm_framework.py ;; esac
  shift 4
  want=$(($(wc -l <"$input") * n))
  mkdir -p "$out"
  touch "$out/samples.jsonl"
  trim "$out/samples.jsonl"
  echo "$(date -u +%FT%TZ) n=$n parallel=$par input=$(basename "$input") $*" >>"$out/commands.txt"
  for _ in 1 2 3; do
    sec=$(left)
    [ "$sec" -gt 0 ] || break
    env "$@" INPUT="$input" OUT_DIR="$out" PARALLEL="$par" N_SAMPLES="$n" timeout "$sec" "$PY" "$fw" >>"$out/log.txt" 2>&1 || true
    trim "$out/samples.jsonl"
    [ "$(wc -l <"$out/samples.jsonl")" -ge "$want" ] && return 0
  done
  echo "INCOMPLETE: $out has $(wc -l <"$out/samples.jsonl") of $want samples"
  return 1
}
# The published loop runs up to 5 turns: its first 3 turns are the published setting (final_stats.py cuts them out).
LOOP="N_INNER=3 MAX_TURNS=5" BEST="N_INNER=6 MAX_TURNS=2 CHIPMATE_VOTE=1 CHIPMATE_RETRY_FRESH=1"
# versus NAME INPUT SAMPLES: the loop and our best setup (run 18), side by side.
versus() {
  arm "final_${1}_loop" "$2" 17 "$3" $LOOP & local a=$!
  arm "final_${1}_best" "$2" 15 "$3" $BEST & local b=$! bad=0
  wait $a || bad=1; wait $b || bad=1; return $bad
}
original() { versus orig "$OG" "$1"; }
rtllm() { versus rtllm "$EV/rtllm44.jsonl" "$1"; }
# changed SAMPLES: our best setup on 32 problems, each as published and with a rule changed (judge/twins.py).
changed() { arm final_changed "$EV/changed.jsonl" 32 "$1" $BEST VEV2_TESTS="$EV/changed_tests"; }
# memory SAMPLES: one round of 6 pairs with the vote on the 57 card problems: no card, the real card, an unrelated card.
memory() {
  local s="N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 CHIPMATE_LIB_MIN_SCORE=63.6"
  arm final_mem_none "$CARDS" 11 "$1" $s & local a=$!
  arm final_mem_real "$CARDS" 11 "$1" $s CHIPMATE_MEMORY=library_verified & local b=$!
  arm final_mem_placebo "$CARDS" 11 "$1" $s CHIPMATE_MEMORY=library_placebo & local c=$! bad=0
  wait $a || bad=1; wait $b || bad=1; wait $c || bad=1; return $bad
}
# stage RUPEES NAME ARGS: start only if the stage and the Rs 25 for copying results still fit. Money decides, never results.
# The second half of a stage is expected to cost what the first half did, if that was more than the estimate.
stage() {
  local cost=$1 now seen=cost_$2
  shift
  [ "${!seen:-0}" -le "$cost" ] || cost=${!seen}
  now=$(spent)
  if [ $((now + cost + 25)) -gt "$BUDGET" ]; then echo "SKIPPED for budget: $* (spent Rs $now, needs Rs $cost)" | tee -a "$EV/stages.txt"; return 0; fi
  echo "$(date -u +%FT%TZ) start $* (spent Rs $now)" | tee -a "$EV/stages.txt"
  "$@" || echo "INCOMPLETE: $*, see log.txt of its arms; re-run this script" | tee -a "$EV/stages.txt"
  printf -v "$seen" %s $(($(spent) - now))
  echo "$(date -u +%FT%TZ) end   $* (spent Rs $(spent))" | tee -a "$EV/stages.txt"
}
stage 165 original 5
stage 90 changed 10
stage 75 memory 5
stage 100 rtllm 5
stage 165 original 10
stage 100 rtllm 10

cp ../../logs/vllm_*.log ../../env_versions.txt ../../grader_check.txt "$EV/" 2>/dev/null || true
(cd "$RUNS" && find final_* -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 shasum -a 256 >final_evidence/MANIFEST.sha256)
echo "ALL DONE, spent about Rs $(spent). Copy runs/final_* to the Mac, check the manifest there, then destroy the instance."
