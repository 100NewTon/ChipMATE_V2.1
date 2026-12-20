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
# 13 finished 2026-12-19 (results committed). FSM difficulty check on the 304 verified memory FSMs (memory_src/fsm_check.py).
# OUT_DIR=runs/4b_fsm_check N_SAMPLES=2 N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 python3 memory_src/fsm_check.py
[ -f ../../data/memory_src/verified_dataset.jsonl ] || gunzip -k ../../data/memory_src/verified_dataset.jsonl.gz
# 14, 15, B0, 16 finished 2026-12-19 (results committed; analysis in plans/run-analysis-2026-12-19.md).
# 14. Repair-record build pass (plan M4): 2,000 clean corpus items, paper settings, 1 sample (~2-2.5 h).
#     Records are extracted afterwards on the Mac: python3 memory_src/build_repairs.py --extract runs/4b_repair_build
# OUT_DIR=runs/4b_repair_build N_SAMPLES=1 N_INNER=3 MAX_TURNS=3 python3 memory_src/build_repairs.py
# 15-16. Verilator lint arms (need Verilator 5 from setup.sh; without it they stop at once and the queue moves on). Runs from here on use the 2026-12-19 harness
#        fixes (leading-x skip, missing != agree), so compare with a baseline run on the same harness, not runs 1/10.
#        Every candidate is saved (turn_logs[].v_codes): run 15 is one turn, so re-voting its candidates offline
#        with lint=False gives its baseline on the same candidates, with no second GPU run.
# 15. Lint pick on run 10's setup (~72 min)
# INPUT=$RW OUT_DIR=runs/4b_n6t1_vote_lintpick N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 CHIPMATE_LINT_PICK=1 python3 vev2/vev2_framework.py
# B0. New baseline: paper settings, current harness, all flags off, every candidate saved (~90 min).
#     Baseline for run 16 and for every memory arm; its candidate logs feed the offline selection study (S).
# INPUT=$RW OUT_DIR=runs/4b_b0                                                                         python3 vev2/vev2_framework.py
# 16. Lint feedback at paper settings (~90 min); compare with B0
# INPUT=$RW OUT_DIR=runs/4b_paper_lint         CHIPMATE_LINT=1                                         python3 vev2/vev2_framework.py

# 17 and 18 finished 2026-12-20 (results committed): 18 = 69.9, 17 = 62.8 (memory hurt). Settings kept below for reference.
# Original plan: 17 -> 18.
# Settings from the 2026-12-19 analysis: 6 candidates with the vote (+5.5 over paper settings), lint off (no gain),
# a fresh second round of 6 only for samples whose agents didn't agree (simulated +4.7), memory frozen before the run:
#   library cards on both rounds (data/memory_src/library.jsonl: 14,520 verified VeriCoder + VeriThoughts items,
#   RTLLM v2 and ChipBench dropped, dev hold-out excluded), shown only when the BM25 match is at least the dev slice's
#   lower quartile (63.6; 57 of 156 VerilogEval specs get a card), and the top-2 repair records from run 14 in the
#   second round's Verilog prompt (data/memory_src/repair_records.jsonl, 251 records).
# LIB=../../data/memory_src/library.jsonl
# REP=../../data/memory_src/repair_records.jsonl
# [ -f $LIB ] || gunzip -k $LIB.gz
# [ -f $REP ] || gunzip -k $REP.gz
# V6E="N_INNER=6 MAX_TURNS=2 CHIPMATE_VOTE=1 CHIPMATE_RETRY_FRESH=1"
# 17. Full system: vote + second round + library cards + repair records (~1.9 h)
# env $V6E CHIPMATE_MEMORY=library_verified CHIPMATE_LIBRARY=$LIB CHIPMATE_LIB_MIN_SCORE=63.6 \
#   CHIPMATE_RETRY_MEMORY=repairs CHIPMATE_REPAIRS=$REP INPUT=$RW OUT_DIR=runs/4b_full python3 vev2/vev2_framework.py
# 18. Control: the same without memory, so the paper can split the gain into second round vs memory (~1.9 h)
# env $V6E INPUT=$RW OUT_DIR=runs/4b_v6e python3 vev2/vev2_framework.py
