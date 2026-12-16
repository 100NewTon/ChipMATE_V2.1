"""Run with `python3 tests/test_vote.py` (or pytest). Needs iverilog on PATH."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.environ["CHIPMATE_VOTE"] = "1"
os.environ["CHIPMATE_COMPILE_REPAIR"] = "1"
from chipmate.backends import Backend
from chipmate.cross_verify import behaviour_vote, compile_error
from chipmate.inference import run_problem

REF = "module RefModule(input a, input b, output y);\n assign y = a & b;\nendmodule"
AND = "module TopModule(input a, input b, output y);\n assign y = a & b;\nendmodule"
OR = "module TopModule(input a, input b, output y);\n assign y = a | b;\nendmodule"
BROKEN = "module TopModule(input a, input b, output y);\n assign y = a & ;\nendmodule"
P_AND = "class TopModule:\n    def eval(self, i):\n        return {'y': i['a'] & i['b']}"
P_OR = "class TopModule:\n    def eval(self, i):\n        return {'y': i['a'] | i['b']}"


def test_compile_error():
    assert compile_error(AND) is None
    assert "syntax error" in compile_error(BROKEN)


def test_vote_picks_majority_behaviour():
    # Two V's say AND, one says OR, one doesn't compile; P's 2:1 for AND.
    v, p, score = behaviour_vote(REF, [OR, BROKEN, AND, AND], [P_OR, P_AND, P_AND])
    assert v == 2 and p == 1 and score == 4


def test_python_votes_break_a_v_tie():
    v, p, _ = behaviour_vote(REF, [OR, AND], [P_AND, P_AND, P_OR])
    assert v == 1 and p == 0


def test_vote_none_when_nothing_simulates():
    assert behaviour_vote(REF, [BROKEN], [P_AND]) is None


class Fake(Backend):
    """Answers prompts from a script; a repair prompt (one that quotes the error) gets `repair`."""
    def __init__(self, first, repair=None):
        self.first, self.repair, self.prompts = first, repair, []

    def generate(self, prompt, n=1, temperature=0.6, max_tokens=4096):
        self.prompts.append(prompt)
        if "failed to compile" in prompt:
            return [f"```verilog\n{self.repair}\n```"] * n
        return [f"```{'python' if 'class' in self.first[0] else 'verilog'}\n{c}\n```" for c in self.first[:n]]


def test_run_problem_repairs_then_votes():
    v = Fake([BROKEN, OR, AND], repair=AND)
    p = Fake([P_AND, P_AND, P_OR])
    r = run_problem(task_id="t", question="y = a AND b", ref_sv=REF, v_backend=v, p_backend=p,
                    n=3, max_turns=1, num_verify_tests=20)
    assert r.turn_logs[0].v_repaired == 1
    assert any("failed to compile" in q and "a & ;" in q for q in v.prompts)
    assert r.verilog.strip() == AND


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
