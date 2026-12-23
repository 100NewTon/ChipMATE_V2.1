"""Multi-agent inference loop with best-of-N sampling and cross-verification.

For each problem, both agents independently sample `n` paired candidates per
turn. The pairs (V_i, P_i) are cross-verified; the highest-match-rate pair
is selected as the shared prefix for the next turn (the "backtrack" mechanism
of the paper -- a turn whose best pair is worse than what we have is rejected
and the previous best is kept). The loop terminates when match_rate reaches
1.0 or when `max_turns` is exhausted.

Defaults (`n=10`, `max_turns=5`) are picked from the inference-grid sweep
reported alongside the paper.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .backends import Backend, answer_stats
from .cross_verify import behaviour_vote, compile_error, cross_verify, lint_sharp, lint_warnings, spec_codes
from .feedback import format_p_feedback, format_v_feedback
from .prompts import (
    build_p_prompt,
    build_v_prompt,
    extract_python,
    extract_verilog,
)


DEFAULT_N: int = 10
DEFAULT_MAX_TURNS: int = 5
DEFAULT_NUM_VERIFY_TESTS: int = 30
DEFAULT_TEMPERATURE: float = 0.6
DEFAULT_SEED: int = 42
# Per-response output cap. 4096 is the backends' built-in default; raise it if answers get cut off.
MAX_TOKENS: int = int(os.environ.get("CHIPMATE_MAX_TOKENS", 4096))
# Memory arm: off (default, prompts byte-identical to the baseline runs) | library | library_verified | library_placebo
MEMORY = os.environ.get("CHIPMATE_MEMORY", "off")
# Second round for samples that didn't agree: turns after the first repeat the first turn's prompt (no previous code,
# no feedback), so they add fresh independent candidates; with CHIPMATE_VOTE the vote pools every round.
RETRY_FRESH = bool(os.environ.get("CHIPMATE_RETRY_FRESH"))
# Repair records (plan M4) shown to the Verilog agent on turns after the first: off | repairs (needs CHIPMATE_REPAIRS)
RETRY_MEMORY = os.environ.get("CHIPMATE_RETRY_MEMORY", "off")
# Final pick by behavioural majority over every candidate of every turn (off = paper's best pair).
VOTE = bool(os.environ.get("CHIPMATE_VOTE"))
# One repair call per Verilog candidate that does not compile, fed the iverilog error.
COMPILE_REPAIR = bool(os.environ.get("CHIPMATE_COMPILE_REPAIR"))
# Add Verilator lint warnings on the carried Verilog to its mismatch feedback (an arm; off = baseline).
LINT = bool(os.environ.get("CHIPMATE_LINT"))
# Rank candidates with a sharp Verilator warning (cross_verify.SHARP_LINT) below clean ones: a tie-break
# after match rate in the best-pair pick, and below every clean group in the vote (an arm; off = baseline).
LINT_PICK = bool(os.environ.get("CHIPMATE_LINT_PICK"))
if LINT or LINT_PICK:  # fail before any GPU time is spent, not on every job
    _ver = subprocess.run(["verilator", "--version"], capture_output=True, text=True).stdout if shutil.which("verilator") else ""
    if not re.match(r"Verilator ([5-9]|\d\d)\.", _ver):
        raise RuntimeError(f"CHIPMATE_LINT/CHIPMATE_LINT_PICK need Verilator 5 on PATH, found: {_ver.strip() or 'none'}")
_LIBRARY = None
_REPAIRS = None
_LIBRARY_LOCK = threading.Lock()


def _library_block(question: str) -> str:
    global _LIBRARY
    with _LIBRARY_LOCK:  # ~30 s build, once per process; frozen, so job order can't change results
        if _LIBRARY is None:
            from .memory import Library
            tiers = ("verified",) if MEMORY == "library_verified" else ("verified", "compiles")
            _LIBRARY = Library(os.environ["CHIPMATE_LIBRARY"], tiers=tiers)
    block = _LIBRARY.placebo_block if MEMORY == "library_placebo" else _LIBRARY.block
    return block(question, float(os.environ.get("CHIPMATE_LIB_MIN_SCORE", 0)), int(os.environ.get("CHIPMATE_LIB_CAP", 1500)))


def _repair_block(question: str) -> str:
    global _REPAIRS
    with _LIBRARY_LOCK:
        if _REPAIRS is None:
            from .memory import RepairBank
            _REPAIRS = RepairBank(os.environ["CHIPMATE_REPAIRS"])
    return _REPAIRS.block(question)

_INVALID_V = "We can not extract the Verilog code in the output."
_INVALID_P = "We can not extract the Python code in the output."


@dataclass
class TurnLog:
    turn: int
    n: int
    best_pair: int
    best_match_rate: float
    all_match_rates: List[float]
    v_lens: List[int]
    p_lens: List[int]
    best_v_so_far: str = ""
    best_mr_so_far: float = -1.0
    v_repaired: int = 0         # candidates that failed to compile and were replaced by a repair
    # What the Verilog agent saw and wrote this turn, for repair records (plan M4)
    v_carry_in: str = ""        # code given as its previous attempt ("" on turn 0)
    v_feedback_in: str = ""     # feedback given on that code
    v_codes: List[str] = field(default_factory=list)  # every candidate, after compile repair
    p_carry_in: str = ""        # the same three for the Python agent
    p_feedback_in: str = ""
    p_codes: List[str] = field(default_factory=list)
    # Per answer (backends.answer_stats): tokens, secs, cut, and log-probabilities when logged. Before compile repair.
    v_stats: List[Optional[dict]] = field(default_factory=list)
    p_stats: List[Optional[dict]] = field(default_factory=list)


@dataclass
class MultiAgentResult:
    """Outcome of running the multi-agent loop on one problem."""

    task_id: str
    verilog: str                # the Verilog implementation the user should keep
    python: str                 # the Python reference model that paired with it
    matched: bool               # True iff a turn reached match_rate == 1.0
    best_match_rate: float      # best cross-verify match rate observed
    best_turn: int              # index of the turn that produced the best pair
    turns_used: int             # number of turns actually executed
    turn_logs: List[TurnLog] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "verilog": self.verilog,
            "python": self.python,
            "matched": self.matched,
            "best_match_rate": self.best_match_rate,
            "best_turn": self.best_turn,
            "turns_used": self.turns_used,
            "turn_logs": [vars(t) for t in self.turn_logs],
        }


def _verify_pair(ref_sv: str, v_code: str, p_code: str,
                 num_tests: int, seed: int, codes=()) -> Dict[str, Any]:
    if v_code.startswith("We can not") or p_code.startswith("We can not"):
        return {
            "match_rate": 0.0, "mismatches": [], "sv_error": None,
            "py_error": None, "num_tests": 0, "has_clk": False,
            "meta_error": "invalid extracted code",
        }
    return cross_verify(ref_sv, v_code, p_code, num_tests=num_tests, seed=seed, codes=codes)


def run_problem(
    *,
    task_id: str,
    question: str,
    ref_sv: str,
    v_backend: Backend,
    p_backend: Optional[Backend] = None,
    n: int = DEFAULT_N,
    max_turns: int = DEFAULT_MAX_TURNS,
    num_verify_tests: int = DEFAULT_NUM_VERIFY_TESTS,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
) -> MultiAgentResult:
    """Run the multi-agent loop on a single problem.

    Parameters
    ----------
    task_id           : Identifier carried through to the result; not interpreted.
    question          : Natural-language specification given to both agents.
    ref_sv            : Verilog source whose port list defines the target interface.
                        Only its port declarations are consulted.
    v_backend         : Backend used to sample Verilog candidates.
    p_backend         : Backend used to sample Python candidates. Defaults to v_backend.
    n                 : Number of (V, P) candidate pairs sampled per turn (best-of-N).
    max_turns         : Maximum number of cross-verification turns.
    num_verify_tests  : Number of random input vectors used per cross-verify call.
    temperature       : Sampling temperature passed to both backends.
    seed              : RNG seed for stimulus generation (also offsets per turn).

    Returns
    -------
    MultiAgentResult
    """
    if p_backend is None:
        p_backend = v_backend
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")

    state: Dict[str, Any] = {
        "v_carry": "", "p_carry": "",
        "v_err_carry": "", "p_err_carry": "",
        "matched": False, "turns": 0,
        "best_v": "", "best_p": "", "best_match_rate": -1.0,
        "best_turn": -1, "best_pair_idx": -1, "best_clean": True,
        "turn_logs": [],
    }

    lib_block = _library_block(question) if MEMORY.startswith("library") else ""
    rep_block = _repair_block(question) if RETRY_MEMORY == "repairs" else ""
    codes = spec_codes(question)  # specific values the spec names, mixed into every stimulus
    all_v: List[str] = []  # every extracted candidate of every turn, for the final vote
    all_p: List[str] = []
    for turn in range(max_turns):
        fresh = RETRY_FRESH and turn > 0
        mem = lib_block if turn == 0 or fresh else ""
        v_mem = mem + (rep_block if turn > 0 else "")  # repair records are Verilog fixes: V agent only
        v_carry_in, v_feedback_in = ("", "") if fresh else (state["v_carry"], state["v_err_carry"])
        p_carry_in, p_feedback_in = ("", "") if fresh else (state["p_carry"], state["p_err_carry"])
        v_prompt = build_v_prompt(
            question, 0 if fresh else turn,
            v_history=[v_carry_in] if v_carry_in else [],
            v_error=v_feedback_in,
            memory=v_mem,
        )
        p_prompt = build_p_prompt(
            question, 0 if fresh else turn,
            p_history=[p_carry_in] if p_carry_in else [],
            p_error=p_feedback_in,
            memory=mem,
        )

        # n V's and n P's drawn in parallel; pair index-wise into n candidates.
        with ThreadPoolExecutor(max_workers=2) as outer:
            fv = outer.submit(v_backend.generate, v_prompt, n, temperature, MAX_TOKENS)
            fp = outer.submit(p_backend.generate, p_prompt, n, temperature, MAX_TOKENS)
            v_outs = fv.result()
            p_outs = fp.result()

        v_codes = [extract_verilog(t or "") or _INVALID_V for t in v_outs]
        p_codes = [extract_python(t or "") or _INVALID_P for t in p_outs]

        v_stats = [answer_stats(t, c) for t, c in zip(v_outs, v_codes)]
        p_stats = [answer_stats(t, c) for t, c in zip(p_outs, p_codes)]

        repaired = 0
        if COMPILE_REPAIR:
            with ThreadPoolExecutor(max_workers=n) as pool:
                errs = list(pool.map(compile_error, v_codes))
                fixes = {i: pool.submit(v_backend.generate,
                                        build_v_prompt(question, 1, [v_codes[i]],
                                                       f"Your Verilog failed to compile:\n{e}"),
                                        1, temperature, MAX_TOKENS)
                         for i, e in enumerate(errs) if e and v_codes[i] != _INVALID_V}
                for i, f in fixes.items():
                    fixed = extract_verilog(f.result()[0] or "")
                    if fixed:  # kept even if still broken: the vote and cross-verify skip it
                        v_codes[i] = fixed
                        repaired += 1
        all_v += [c for c in v_codes if c != _INVALID_V]
        all_p += [c for c in p_codes if c != _INVALID_P]

        with ThreadPoolExecutor(max_workers=n) as vpool:
            futs = {
                vpool.submit(_verify_pair, ref_sv, v_codes[i], p_codes[i],
                             num_verify_tests, seed + turn, codes): i
                for i in range(n)
            }
            results: List[Optional[Dict[str, Any]]] = [None] * n
            for f in as_completed(futs):
                i = futs[f]
                results[i] = f.result()

        if LINT_PICK:
            with ThreadPoolExecutor(max_workers=n) as pool:
                clean = [not s for s in pool.map(lambda c: not c.startswith("We can not") and lint_sharp(c), v_codes)]
        else:
            clean = [True] * n
        best_i = -1
        best_key = (-1.0, True)  # (rate, clean); with all-clean this is the old strict `mr > best_mr`
        for i, vr in enumerate(results):
            key = ((vr or {}).get("match_rate", -1.0) or -1.0, clean[i])
            if key > best_key:
                best_key = key
                best_i = i
        best_mr = best_key[0]

        bv, bp = v_codes[best_i], p_codes[best_i]
        bverify = results[best_i] or {}
        state["turns"] = turn + 1
        # Backtrack rule: update best only if the new pair strictly improves (clean beats sharp at equal rate).
        if best_key > (state["best_match_rate"], state["best_clean"]):
            state["best_match_rate"] = best_mr
            state["best_clean"] = clean[best_i]
            state["best_v"] = bv
            state["best_p"] = bp
            state["best_turn"] = turn
            state["best_pair_idx"] = best_i

        state["v_carry"] = bv if not bv.startswith("We can not") else state["v_carry"]
        state["p_carry"] = bp if not bp.startswith("We can not") else state["p_carry"]
        state["v_err_carry"] = format_v_feedback(bverify) if bverify.get("match_rate", 0.0) < 1.0 else ""
        state["p_err_carry"] = format_p_feedback(bverify) if bverify.get("match_rate", 0.0) < 1.0 else ""
        if LINT and state["v_err_carry"]:
            warns = lint_warnings(bv) if not bv.startswith("We can not") else ()
            if warns:
                state["v_err_carry"] += "\nVerilator lint warnings on your code:\n" + "\n".join(
                    f"  {code}: {msg}" for code, msg in warns[:8])

        turn_log = TurnLog(
            turn=turn, n=n, best_pair=best_i, best_match_rate=best_mr,
            all_match_rates=[(r or {}).get("match_rate", -1.0) for r in results],
            v_lens=[len(c) for c in v_codes],
            p_lens=[len(c) for c in p_codes],
            best_v_so_far=state["best_v"],
            best_mr_so_far=state["best_match_rate"],
            v_repaired=repaired,
            v_carry_in=v_carry_in, v_feedback_in=v_feedback_in, v_codes=list(v_codes),
            p_carry_in=p_carry_in, p_feedback_in=p_feedback_in, p_codes=list(p_codes),
            v_stats=v_stats, p_stats=p_stats,
        )
        state["turn_logs"].append(turn_log)

        if best_mr >= 1.0:
            state["matched"] = True
            break

    if os.environ.get("CHIPMATE_NO_BACKTRACK"):
        # Ablation: return the last turn's best pair instead of the best pair seen
        # across all turns (disables the paper's keep-only-improvements rule).
        verilog = state["v_carry"] or state["best_v"] or ""
        python = state["p_carry"] or state["best_p"] or ""
    else:
        verilog = state["best_v"] or state["v_carry"] or ""
        python = state["best_p"] or state["p_carry"] or ""
    if VOTE and all_v:
        pick = behaviour_vote(ref_sv, all_v, all_p, num_tests=num_verify_tests, seed=seed, codes=codes, lint=LINT_PICK)
        if pick:  # None when no candidate simulates: keep the paper's pick
            verilog = all_v[pick[0]]
            python = all_p[pick[1]] if pick[1] is not None else python
    return MultiAgentResult(
        task_id=task_id,
        verilog=verilog,
        python=python,
        matched=state["matched"],
        best_match_rate=state["best_match_rate"],
        best_turn=state["best_turn"],
        turns_used=state["turns"],
        turn_logs=state["turn_logs"],
    )
