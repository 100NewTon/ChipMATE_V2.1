"""Run with `python3 tests/test_cross_verify.py` (or pytest). Needs iverilog and Verilator 5 on PATH."""
import contextlib, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from chipmate import feedback, inference
from chipmate.backends import Backend
from chipmate.cross_verify import behaviour_vote, compile_error, cross_verify, gen_stimuli, lint_sharp, lint_warnings, parse_ports, run_tool

BUF_REF = "module RefModule(input a, output y);\n assign y = a;\nendmodule"
LOAD_REF = "module RefModule(input clk, input load, input [7:0] d, output [7:0] q);\nendmodule"
# No reset: q is x until the first load, as in VerilogEval's timer/rule90/shift18.
LOAD_V = ("module TopModule(input clk, input load, input [7:0] d, output reg [7:0] q);\n"
          " always @(posedge clk) if (load) q <= d;\nendmodule")
LOAD_P = ("class TopModule:\n    def __init__(self): self.q = 0\n"
          "    def eval(self, i):\n        if i['load']: self.q = i['d']\n        return {'q': self.q}")
NEVER_V = "module TopModule(input clk, input load, input [7:0] d, output [7:0] q);\nendmodule"


def test_missing_on_both_sides_is_not_agreement():
    undriven = "module TopModule(input a, output y);\nendmodule"
    r = cross_verify(BUF_REF, undriven, "class TopModule:\n  def eval(self, i): return {}", 30)
    assert r["match_rate"] == 0.0


def test_x_before_first_load_is_skipped():
    assert cross_verify(LOAD_REF, LOAD_V, LOAD_P, 200)["match_rate"] == 1.0


def test_output_that_is_always_x_still_fails():
    assert cross_verify(LOAD_REF, NEVER_V, LOAD_P, 200)["match_rate"] == 0.0


def test_vote_counts_python_that_agrees_after_x():
    v, p, score = behaviour_vote(LOAD_REF, [LOAD_V], [LOAD_P], num_tests=200)
    assert (v, p, score) == (0, 0, 2)


def test_error_in_log_fails_compile_like_the_grader():
    # iverilog exits 0 here but prints "$error ... cannot be synthesized"; VerilogEval's grader fails it
    code = ("module TopModule(input a, output reg y);\n"
            " always_comb begin y = a; if (a === 1'bx) $error(\"x\"); end\nendmodule")
    assert compile_error(code) is not None
    assert cross_verify(BUF_REF, code, "class TopModule:\n  def eval(self, i): return {'y': i['a']}", 10)["sv_error"]


AND_REF = "module RefModule(input a, input b, output y);\nendmodule"
AND = "module TopModule(input a, input b, output y);\n assign y = a & b;\nendmodule"
# Same behaviour as AND / OR, but read an undriven wire (masked to 0), so Verilator says UNDRIVEN.
SHARP_AND = "module TopModule(input a, input b, output y);\n wire z;\n assign y = (a & b) | (z & 1'b0);\nendmodule"
SHARP_OR = "module TopModule(input a, input b, output y);\n wire z;\n assign y = (a | b) | (z & 1'b0);\nendmodule"
P_AND = "class TopModule:\n    def eval(self, i):\n        return {'y': i['a'] & i['b']}"
MESSY = """module TopModule(input clk, input a, input [3:0] b, output reg q, output [1:0] w, output u);
  always @(posedge clk) q = a;
  always @(posedge clk) if (b[0]) q <= ~a;
  assign w = b;
  assign t_typo = a;
endmodule"""


def test_lint_codes_and_short_paths():
    codes = {c for c, _ in lint_warnings(MESSY)}
    assert {"MULTIDRIVENPROC", "BLKSEQ", "UNDRIVEN", "WIDTHTRUNC", "IMPLICIT"} <= codes
    assert all(msg.startswith("dut.sv:") for _, msg in lint_warnings(MESSY))
    assert lint_sharp(MESSY) and lint_sharp(SHARP_AND)
    assert lint_warnings(AND) == () and not lint_sharp(AND)


def test_lint_ignores_verilator_errors():
    assert lint_warnings("not verilog at all") == ()


def test_vote_lint_ranks_sharp_groups_below_clean():
    assert behaviour_vote(AND_REF, [SHARP_OR, SHARP_OR, AND], [])[0] == 0  # off: majority wins
    assert behaviour_vote(AND_REF, [SHARP_OR, SHARP_OR, AND], [], lint=True)[0] == 2


def test_vote_lint_returns_clean_member_of_group():
    assert behaviour_vote(AND_REF, [SHARP_AND, AND], [])[0] == 0
    assert behaviour_vote(AND_REF, [SHARP_AND, AND], [], lint=True)[0] == 1


class Fake(Backend):
    def __init__(self, codes):
        self.codes, self.prompts = codes, []

    def generate(self, prompt, n=1, temperature=0.6, max_tokens=4096):
        self.prompts.append(prompt)
        lang = "python" if "class" in self.codes[0] else "verilog"
        return [f"```{lang}\n{c}\n```" for c in self.codes[:n]]


@contextlib.contextmanager
def flags(**kw):
    """Set inference arm flags for one test (other test files may have set them via the env)."""
    kw = {"VOTE": False, "COMPILE_REPAIR": False, "LINT": False, "LINT_PICK": False, "RETRY_FRESH": False,
          "RETRY_MEMORY": "off", "MEMORY": "off", **kw}
    old = {k: getattr(inference, k) for k in kw}
    for k, v in kw.items():
        setattr(inference, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(inference, k, v)


def run(v, p, n, turns):
    return inference.run_problem(task_id="t", question="y = a AND b", ref_sv=AND_REF, v_backend=v,
                                 p_backend=p, n=n, max_turns=turns, num_verify_tests=20)


def test_lint_pick_breaks_ties_toward_clean():
    for on, want in ((False, SHARP_AND), (True, AND)):  # all three pairs match 1.0
        with flags(LINT_PICK=on):
            r = run(Fake([SHARP_AND, AND, AND]), Fake([P_AND] * 3), 3, 1)
        assert r.verilog.strip() == want and r.matched


def test_lint_feedback_reaches_next_prompt():
    for on in (False, True):
        with flags(LINT=on):
            v = Fake([SHARP_OR])
            r = run(v, Fake([P_AND]), 1, 2)
        assert not r.matched and len(v.prompts) == 2
        assert ("Verilator lint warnings" in v.prompts[1] and "UNDRIVEN" in v.prompts[1]) == on
        assert ("Verilator lint warnings" in r.turn_logs[1].v_feedback_in) == on


def test_lint_flag_without_verilator_stops_at_import():
    import subprocess
    path = os.pathsep.join(d for d in os.environ["PATH"].split(os.pathsep)
                           if not os.path.exists(os.path.join(d, "verilator")))
    r = subprocess.run([sys.executable, "-c", "import chipmate.inference"], capture_output=True, text=True,
                       cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
                       env={**os.environ, "PATH": path, "CHIPMATE_LINT": "1"})
    assert r.returncode != 0 and "need Verilator 5" in r.stderr


def test_run_tool_timeout_kills_grandchildren():
    # like iverilog -> ivl: a grandchild keeps the pipe open; a plain subprocess.run(timeout=1) waits 20 s
    import subprocess, time
    t0 = time.time()
    try:
        run_tool(["sh", "-c", "sleep 20 & sleep 20"], 1)
        assert False, "expected a timeout"
    except subprocess.TimeoutExpired:
        pass
    assert time.time() - t0 < 5
    assert run_tool(["sh", "-c", "echo hi"], 5).stdout == "hi\n"


def test_float_width_from_division():
    ins, _ = parse_ports("module M #(parameter W = 8) (input [W/2-1:0] a, output y);\nendmodule")
    assert ins == [("a", 4)] and isinstance(ins[0][1], int)
    gen_stimuli(ins, 5)  # crashed with `int << float`


def test_feedback_history_is_opt_in():
    wrong = LOAD_V.replace("q <= d", "q <= d + 8'd17")
    r = cross_verify(LOAD_REF, wrong, LOAD_P, 200)
    assert r["mismatches"] and r["mismatches"][0]["history"]
    feedback.HISTORY = False
    off = feedback.format_v_feedback(r)
    assert "Cycles before" not in off and "0x" not in off
    feedback.HISTORY = True
    try:
        on = feedback.format_v_feedback(r)
        assert "Cycles before test" in on and "0x" in on
        assert "Cycles before test" in feedback.format_p_feedback(r)
    finally:
        feedback.HISTORY = False




def test_fresh_retry_repeats_first_prompt():
    for on in (False, True):
        with flags(RETRY_FRESH=on):
            v, p = Fake([SHARP_OR]), Fake([P_AND])
            r = run(v, p, 1, 2)
        assert not r.matched and len(v.prompts) == 2 and len(r.turn_logs) == 2
        assert (v.prompts[1] == v.prompts[0] and p.prompts[1] == p.prompts[0]) == on
        assert (r.turn_logs[1].v_carry_in == "") == on


def test_fresh_retry_skipped_when_first_round_agrees():
    with flags(RETRY_FRESH=True, VOTE=True):
        v = Fake([AND])
        r = run(v, Fake([P_AND]), 1, 2)
    assert r.matched and len(v.prompts) == 1


def test_repair_records_reach_only_the_second_verilog_prompt():
    import json
    from chipmate import memory
    rec = {"id": "x/1", "spec": "and gate y = a AND b", "error_class": "mismatch", "feedback": "y wrong",
           "diff": "-assign y = a | b;\n+assign y = a & b;", "fixed": "module m; endmodule"}
    import pathlib, tempfile
    f = pathlib.Path(tempfile.mkdtemp()) / "r.jsonl"
    f.write_text(json.dumps(rec) + "\n")
    old = inference._REPAIRS
    inference._REPAIRS = memory.RepairBank(str(f))
    try:
        with flags(RETRY_FRESH=True, RETRY_MEMORY="repairs"):
            v, p = Fake([SHARP_OR]), Fake([P_AND])
            run(v, p, 1, 2)
    finally:
        inference._REPAIRS = old
    assert memory.REPAIR_LABEL not in v.prompts[0] and memory.REPAIR_LABEL in v.prompts[1]
    assert "+assign y = a & b;" in v.prompts[1]
    assert not any(memory.REPAIR_LABEL in q for q in p.prompts)


def test_placebo_matches_abstention_and_differs_from_real():
    import json
    from chipmate import memory
    items = [{"id": f"verithoughts/{i}", "source": "verithoughts", "tier": "verified",
              "spec": f"lfsr shift register taps {i}" if i < 5 else f"traffic light controller {i}",
              "verilog": f"module m{i}(); // body {i}\nendmodule"} for i in range(60)]
    import pathlib, tempfile
    f = pathlib.Path(tempfile.mkdtemp()) / "lib.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in items))
    lib = memory.Library(str(f))
    real, plac = lib.block("lfsr shift register"), lib.placebo_block("lfsr shift register")
    assert real and plac and real != plac
    assert not any(f"// body {i}\n" in plac for i in range(5)) and any(f"// body {i}\n" in real for i in range(5))
    assert plac == lib.placebo_block("lfsr shift register")  # same card for every sample
    assert lib.placebo_block("lfsr shift register", min_score=1e9) == "" == lib.block("lfsr shift register", min_score=1e9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
