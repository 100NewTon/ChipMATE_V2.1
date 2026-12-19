#!/usr/bin/env bash
# Route A queue for the 4B pair. Runs are in priority order: the most important finish first.
# Prerequisite: vLLM serving ChipMATE-V-4B on :8001 and ChipMATE-P-4B on :8002.
# Defaults in the drivers are the paper protocol (N_SAMPLES=10, N_INNER=3, MAX_TURNS=3, NUM_VERIFY_TESTS=1000, temp 1.0).
# Every run resumes from its samples.jsonl, so re-running this script after an interruption is safe.
set -x
cd "$(dirname "$0")"
# Problems run at once. 8 leaves an A100 mostly idle; smoke_test.sh measures with 32.
export PARALLEL=${PARALLEL:-32}
# Python from setup.sh's virtualenv when present.
PATH=${VENV:-$HOME/venv}/bin:$PATH
RW=../examples/verilogeval_v2_reworded_v2.jsonl
OG=../examples/verilogeval_v2.jsonl
RTLLM=../examples/rtllm_v2.jsonl

# Runs 1, 2, 4, 6 finished 2026-12-16 (results on the Mac; runs/ is not in git, so a fresh clone would redo them).
# 1. Paper settings, reworded specs
# INPUT=$RW OUT_DIR=runs/4b_paper                                   python3 vev2/vev2_framework.py
# 2. Verilog agent alone (1 candidate, 1 turn: the Python agent cannot affect the output)
# INPUT=$RW OUT_DIR=runs/4b_vonly       N_INNER=1 MAX_TURNS=1        python3 vev2/vev2_framework.py
# 3. RTLLM v2 (skipped if the input file has not been built)
# if [ -f "$RTLLM" ]; then
#   INPUT=$RTLLM OUT_DIR=runs/4b_rtllm                               python3 rtllm/rtllm_framework.py
# else
#   echo "SKIP RTLLM: $RTLLM not found"
# fi
# 4. Original (not reworded) specs: memorization check
# INPUT=$OG OUT_DIR=runs/4b_paper_origspec                          python3 vev2/vev2_framework.py
# 5. Without the keep-only-improvements rule
# CHIPMATE_NO_BACKTRACK=1 INPUT=$RW OUT_DIR=runs/4b_nobacktrack     python3 vev2/vev2_framework.py
# 6. Best-of-3 selection, no feedback rounds
# INPUT=$RW OUT_DIR=runs/4b_n3t1        MAX_TURNS=1                  python3 vev2/vev2_framework.py
# 7-8. N x T sweep points (cut these first if over budget)
# INPUT=$RW OUT_DIR=runs/4b_n5t3        N_INNER=5                    python3 vev2/vev2_framework.py
# INPUT=$RW OUT_DIR=runs/4b_n3t5        MAX_TURNS=5                  python3 vev2/vev2_framework.py
# 9. Repo's own settings (paper_repro README protocol)
# INPUT=$RW OUT_DIR=runs/4b_repo        N_INNER=5 NUM_VERIFY_TESTS=30 N_SAMPLES=5 python3 vev2/vev2_framework.py
# 10-12 finished 2026-12-17 (results on the Mac). Selection fixes from the run-1/2/4 analysis. One turn, 6 pairs ≈ the paper's ~12 generations per sample.
# INPUT=$RW OUT_DIR=runs/4b_n6t1_vote        N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1                           python3 vev2/vev2_framework.py
# INPUT=$RW OUT_DIR=runs/4b_n6t1_vote_repair N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 CHIPMATE_COMPILE_REPAIR=1 python3 vev2/vev2_framework.py
# INPUT=$RW OUT_DIR=runs/4b_paper_vote       CHIPMATE_VOTE=1                                                 python3 vev2/vev2_framework.py
# 13. FSM difficulty check: the 304 verified memory FSMs, graded by their own testbench or reference (memory_src/fsm_check.py).
#     Run 10's settings, 2 samples each (~30-40 min). Needs the committed verified_dataset.jsonl.gz.
[ -f ../../data/memory_src/verified_dataset.jsonl ] || gunzip -k ../../data/memory_src/verified_dataset.jsonl.gz
OUT_DIR=runs/4b_fsm_check N_SAMPLES=2 N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 python3 memory_src/fsm_check.py
