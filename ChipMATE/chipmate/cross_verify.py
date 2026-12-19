"""Cross-verify a Verilog DUT against a Python reference model.

Both implementations are driven with the SAME random input stimuli; outputs are
compared cycle by cycle. No golden testbench or reference implementation is
consulted -- only the port list of a reference Verilog file is read so we can
build a stimulus harness that matches the target interface.

This module is the run-time core of the multi-agent workflow described in the
ChipMATE paper (Section 2.2): the two agents agree on correctness iff
match_rate reaches 1.0 on a shared set of random vectors.

External requirements: `iverilog` and `vvp` must be on PATH; `verilator` (5.x) for the lint arms.
"""
import functools
import json
import os
import random
import re
import signal
import subprocess
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run_tool(cmd, timeout, cwd=None):
    """subprocess.run(capture_output, text) that kills the whole process group on timeout.

    iverilog runs ivlpp and ivl as children: a plain timeout kills only iverilog, ivl keeps the
    output pipe open, and the caller then waits on it forever (it stalled the 2026-12-19 run 14).
    """
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         errors='replace', start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def normalize_module_name(sv_code, target="TopModule"):
    """Rename the first `module <name>` declaration to a canonical name.

    The Verilog prompts ask the model to write `module top_module(...)` but the
    stimulus harness instantiates `TopModule dut(...)`. We bridge the two by
    rewriting the user's top-level module name to the canonical form here.
    Sub-module instantiations inside the DUT are left untouched.
    """
    m = re.search(r'\bmodule\s+(\w+)', sv_code)
    if not m:
        return sv_code
    old = m.group(1)
    if old == target:
        return sv_code
    # Rename only the first `module <old>` declaration.
    sv_code = re.sub(r'\bmodule\s+' + re.escape(old), f'module {target}',
                     sv_code, count=1)
    # SystemVerilog `endmodule : <old>` style labels.
    sv_code = re.sub(r'endmodule\s*:\s*' + re.escape(old) + r'\b',
                     f'endmodule : {target}', sv_code)
    return sv_code


def parse_ports(verilog_code):
    """Extract (name, width_in_bits) for each input/output port.

    Returns (inputs, outputs). Both are lists of (name, width).
    """
    code = re.sub(r'//[^\n]*', '', verilog_code)
    code = re.sub(r'/\*[\s\S]*?\*/', '', code)
    code = code.split('endmodule')[0]  # only the first (top) module's ports
    # Parameter defaults, so widths like [WIDTH-1:0] resolve.
    params = {}
    for m in re.finditer(r'\b(?:local)?param(?:eter)?\s+(?:integer\s+)?(\w+)\s*=\s*([^,;)]+)', code):
        try:
            params[m.group(1)] = int(eval(m.group(2), {"__builtins__": {}}, dict(params)))
        except Exception:
            pass
    inputs, outputs = [], []
    # One declaration may name several ports: `input [7:0] a, b`.
    for m in re.finditer(
        r'\b(input|output)\b\s*(?:(?:reg|wire|logic)\b\s*)?(?:signed\b\s*)?(?:\[([^\]]+)\])?\s*'
        r'(\w+(?:\s*,\s*(?!(?:input|output|inout)\b)\w+)*)', code
    ):
        direction, wexpr, names = m.group(1), m.group(2), m.group(3)
        w = 1
        if wexpr:
            parts = wexpr.split(':')
            if len(parts) == 2:
                try:
                    hi, lo = (eval(x.strip(), {"__builtins__": {}}, dict(params)) for x in parts)
                    w = int(abs(hi - lo)) + 1
                except Exception:
                    w = 32
        for name in re.split(r'\s*,\s*', names):
            (inputs if direction == 'input' else outputs).append((name, w))
    return inputs, outputs


def is_reset(n):
    n = n.lower()
    return 'reset' in n or 'rst' in n


def is_active_low(n):
    n_ = n.lower()
    # resetn / aresetn / rstn are active-low too; missing them held those designs in reset all test
    return n_.endswith(('_n', '_b', '_l', 'resetn', 'rstn')) or n_.startswith('n_')


def spec_codes(text):
    """Values of the sized or hex literals in a spec (16'he06b, 0x34), used as extra stimulus values."""
    out = set()
    for m in re.finditer(r"\b\d+'([bdho])([0-9a-f_]+)\b|\b0x([0-9a-f]+)\b", text.lower()):
        base = {'b': 2, 'd': 10, 'h': 16, 'o': 8}[m.group(1)] if m.group(1) else 16
        try:
            out.add(int((m.group(2) or m.group(3)).replace('_', ''), base))
        except ValueError:
            pass
    return sorted(out)


def gen_stimuli(inputs, num_tests, seed=42, resets=(), codes=()):
    """Sample input vectors; clk is driven by the harness.

    Data inputs alternate 50-vector blocks of uniform random values and slowly changing
    ones (each input changes with p=0.2), so sequence detectors see long runs; values
    from `codes` are mixed in so specific codes get hit. After the num_tests clean
    vectors comes a tail of num_tests // 4 that pulses each reset (p=1/8); it goes last
    so deep counters still get num_tests cycles without a reset.
    """
    rng = random.Random(seed)
    data = [(n, w) for n, w in inputs if n.lower() != 'clk' and not is_reset(n)]
    fits = {n: [c for c in codes if c < (1 << w)] for n, w in data}
    cur = {n: 0 for n, _ in data}
    stims = []
    for i in range(num_tests + (num_tests // 4 if resets else 0)):
        slow = (i // 50) % 2 == 1
        for n, w in data:
            if not slow or rng.random() < 0.2:
                use_code = fits[n] and rng.random() < 0.2
                cur[n] = rng.choice(fits[n]) if use_code else rng.randint(0, (1 << w) - 1)
        s = dict(cur)
        if i >= num_tests:
            for r, _, active_low in resets:
                asserted = rng.random() < 1 / 8
                s[r] = (0 if active_low else 1) if asserted else (1 if active_low else 0)
        stims.append(s)
    return stims


def build_stim_testbench(inputs, outputs, stimuli, has_clk, resets):
    lines = [
        "`timescale 1ns/1ps",
        "module stim_tb();",
    ]
    for n, w in inputs:
        bits = f"[{w-1}:0] " if w > 1 else ""
        lines.append(f"  reg {bits}{n};")
    for n, w in outputs:
        bits = f"[{w-1}:0] " if w > 1 else ""
        lines.append(f"  wire {bits}{n};")
    conns = ", ".join(f".{n}({n})" for n, _ in inputs + outputs)
    lines.append(f"  TopModule dut ({conns});")
    if has_clk:
        lines.append("  initial clk = 0;")
        lines.append("  always #5 clk = ~clk;")
    lines.append("  initial begin")
    for n, _ in inputs:
        if n.lower() == 'clk':
            continue
        lines.append(f"    {n} = 0;")
    # Assert reset for three cycles (matches Python harness exactly).
    for r, _, active_low in resets:
        asserted = 0 if active_low else 1
        lines.append(f"    {r} = {asserted};")
    if has_clk:
        lines.append("    @(posedge clk); #1;")
        lines.append("    @(posedge clk); #1;")
        lines.append("    @(posedge clk); #1;")
    for r, _, active_low in resets:
        deasserted = 1 if active_low else 0
        lines.append(f"    {r} = {deasserted};")
    if has_clk:
        lines.append("    @(posedge clk); #1;")
    for idx, stim in enumerate(stimuli):
        assigns = " ".join(f"{n} = 'h{v:x};" for n, v in stim.items())
        lines.append(f"    {assigns}")
        fmts = " ".join(f"{n}=%0d" for n, _ in outputs)
        args = ", ".join(n for n, _ in outputs)
        if has_clk:
            # Also read just before the edge: shows Mealy outputs, async reset and negedge logic.
            lines.append("    @(negedge clk); #1;")
            lines.append(f'    $display("PRE_{idx} {fmts}", {args});')
            lines.append("    @(posedge clk); #1;")
        else:
            lines.append("    #1;")
        lines.append(f'    $display("TEST_{idx} {fmts}", {args});')
    lines.append("    $finish;")
    lines.append("  end")
    lines.append("  initial begin #100000 $display(\"TIMEOUT\"); $finish; end")
    lines.append("endmodule")
    return "\n".join(lines)


def simulate_verilog(dut_sv, inputs, outputs, stimuli, has_clk, resets, timeout=30):
    """Compile and run the DUT against the generated stimulus testbench.

    Returns (per_test_outputs, error). per_test_outputs is a list of dicts
    mapping output port name to integer value, read after the clock edge, plus
    `<name>@pre` read before it (clocked designs only); error is None on success.
    """
    tb = build_stim_testbench(inputs, outputs, stimuli, has_clk, resets)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "dut.sv").write_text(dut_sv)
        (td / "tb.sv").write_text(tb)
        try:
            cp = run_tool(["iverilog", "-g2012", "-o", "sim.vvp", "-s", "stim_tb",
                           str(td / "dut.sv"), str(td / "tb.sv")], timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return None, "sv_compile_timeout"
        # Same rule as the VerilogEval grader: any "error" in the log fails (iverilog can exit 0 on one)
        if cp.returncode != 0 or "error" in cp.stdout + cp.stderr:
            err = (cp.stdout + "\n" + cp.stderr).strip()[:1500]
            return None, f"sv_compile_fail: {err}"
        try:
            rp = subprocess.run(
                ["vvp", "-n", "sim.vvp"], capture_output=True, text=True,
                timeout=timeout, errors='replace', cwd=td,
            )
        except subprocess.TimeoutExpired:
            return None, "sv_sim_timeout"
        out = rp.stdout
        if "TIMEOUT" in out:
            return None, "sv_sim_hang"
        results = [{} for _ in stimuli]
        for line in out.splitlines():
            m = re.match(r"(TEST|PRE)_(\d+)\s+(.*)", line.strip())
            if not m:
                continue
            idx = int(m.group(2))
            if idx >= len(results):
                continue
            suffix = "@pre" if m.group(1) == "PRE" else ""
            for pair in re.finditer(r"(\w+)=(-?\d+)", m.group(3)):
                results[idx][pair.group(1) + suffix] = int(pair.group(2))
        return results, None


def simulate_python(dut_py, inputs, outputs, stimuli, has_clk, resets, timeout=30):
    """Execute the Python reference model in an isolated subprocess.

    Returns (per_test_outputs, error) in the same shape as simulate_verilog().
    The user code is expected to define `class TopModule` with a single
    `eval(self, inputs: dict) -> dict` entry point.
    """
    harness = textwrap.dedent("""
        import sys, json, os
        _USER_CODE = open(sys.argv[1]).read()
        _STIMS    = json.load(open(sys.argv[2]))
        _RESETS   = json.load(open(sys.argv[3]))
        _OUTPUTS  = json.load(open(sys.argv[4]))
        _HAS_CLK  = bool(int(sys.argv[5]))

        _NS = {}
        exec(_USER_CODE, _NS)
        if "TopModule" not in _NS:
            print("PY_ERR: no TopModule class", file=sys.stderr); sys.exit(2)
        dut = _NS["TopModule"]()

        if _HAS_CLK and _RESETS:
            for _ in range(3):
                reset_inputs = {}
                for name, active_low in _RESETS:
                    reset_inputs[name] = 0 if active_low else 1
                for stim in _STIMS[:1]:
                    for k in stim:
                        reset_inputs.setdefault(k, 0)
                try:
                    dut.eval(reset_inputs)
                except Exception as e:
                    print(f"PY_ERR_RESET: {type(e).__name__}: {e}", file=sys.stderr); sys.exit(3)
            deassert = {name: (1 if active_low else 0) for name, active_low in _RESETS}
            for stim in _STIMS[:1]:
                for k in stim:
                    deassert.setdefault(k, 0)
            try:
                dut.eval(deassert)
            except Exception as e:
                print(f"PY_ERR_DEASSERT: {type(e).__name__}: {e}", file=sys.stderr); sys.exit(3)

        results = []
        for idx, stim in enumerate(_STIMS):
            inp = dict(stim)
            for name, active_low in _RESETS:
                inp.setdefault(name, 1 if active_low else 0)
            try:
                out = dut.eval(inp)
            except Exception as e:
                print(f"PY_ERR_EVAL_{idx}: {type(e).__name__}: {e}", file=sys.stderr); sys.exit(4)
            if not isinstance(out, dict):
                print(f"PY_ERR_EVAL_{idx}: returned non-dict: {type(out).__name__}", file=sys.stderr); sys.exit(5)
            row = {}
            for pname in _OUTPUTS:
                v = out.get(pname, None)
                if v is None:
                    row[pname] = None
                else:
                    try:
                        row[pname] = int(v)
                    except Exception:
                        row[pname] = None
            results.append(row)
        print("PY_RESULTS " + json.dumps(results))
    """).lstrip()

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "harness.py").write_text(harness)
        (td / "user.py").write_text(dut_py)
        (td / "stims.json").write_text(json.dumps(stimuli))
        (td / "resets.json").write_text(json.dumps([[r, al] for r, _, al in resets]))
        (td / "outputs.json").write_text(json.dumps([n for n, _ in outputs]))
        try:
            cp = subprocess.run(
                ["python3", str(td / "harness.py"), str(td / "user.py"),
                 str(td / "stims.json"), str(td / "resets.json"),
                 str(td / "outputs.json"), "1" if has_clk else "0"],
                capture_output=True, text=True, timeout=timeout, errors='replace',
            )
        except subprocess.TimeoutExpired:
            return None, "py_exec_timeout"
        if cp.returncode != 0:
            err = cp.stderr.strip()[:800]
            return None, f"py_exec_fail: {err}"
        for line in cp.stdout.splitlines():
            if line.startswith("PY_RESULTS "):
                try:
                    return json.loads(line[len("PY_RESULTS "):]), None
                except Exception as e:
                    return None, f"py_parse_fail: {e}"
        return None, "py_no_results"


def compile_error(dut_sv, timeout=30):
    """iverilog error text for a lone DUT, or None if it compiles."""
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "dut.sv"
        f.write_text(normalize_module_name(dut_sv))
        try:
            cp = run_tool(["iverilog", "-g2012", "-o", str(Path(td) / "a.out"), str(f)], timeout)
        except subprocess.TimeoutExpired:
            return "iverilog timed out"
        log = cp.stdout + cp.stderr
        return None if cp.returncode == 0 and "error" not in log else log.replace(str(f), "dut.sv").strip()[:1500]


# Verilator codes that mostly mark wrong answers (run 1 final answers, wrong:correct):
# two drivers 21:1, undriven 7:0, blocking `=` in clocked logic 39:7.
SHARP_LINT = frozenset({"MULTIDRIVEN", "MULTIDRIVENPROC", "UNDRIVEN", "BLKSEQ"})
# Style-only codes left out of the lint (file name, unused signals, trailing newline).
_LINT_OFF = ["-Wno-DECLFILENAME", "-Wno-EOFNEWLINE", "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM"]


@functools.lru_cache(maxsize=4096)  # the same text is linted once (vote, pick and feedback all ask)
def lint_warnings(dut_sv, timeout=60):
    """Verilator -Wall lint of a lone DUT: tuple of (code, "dut.sv:line:col: message").

    Only warnings are returned; Verilator's own errors (often constructs it does not support that
    iverilog accepts) give nothing, so they never count against a candidate.
    """
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "dut.sv"
        f.write_text(normalize_module_name(dut_sv))
        try:
            cp = run_tool(["verilator", "--lint-only", "-Wall", "-Wno-fatal", *_LINT_OFF,
                           "--top-module", "TopModule", str(f)], timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return ()
        return tuple((m.group(1), m.group(2).replace(str(f), "dut.sv").strip())
                     for m in re.finditer(r"^%Warning-(\w+): (.*)$", cp.stdout + cp.stderr, re.M))


def lint_sharp(dut_sv):
    """True if Verilator gives a warning from SHARP_LINT."""
    return any(code in SHARP_LINT for code, _ in lint_warnings(dut_sv))


def mismatched_cells(sv_out, py_out, outputs):
    """(test, output) cells where Verilog and Python disagree; returns (cells, cells_compared).

    A missing value (Verilog x/z, or a key the Python left out) never agrees, except a Verilog
    x before that output first has a value: an unreset register is x until loaded, and Python
    has no x. An output that is never anything but x stays a mismatch on every cell.
    """
    bad, total = [], 0
    for name, _ in outputs:
        first = next((i for i, row in enumerate(sv_out) if row.get(name) is not None), len(sv_out))
        for i in range(first if first < len(sv_out) else 0, len(sv_out)):
            total += 1
            v, p = sv_out[i].get(name), py_out[i].get(name)
            if v is None or v != p:
                bad.append((i, name))
    return bad, total


def behaviour_vote(ref_sv, v_codes, p_codes, num_tests=300, seed=7, codes=(), lint=False):
    """Pick the Verilog whose simulated behaviour the most candidates share.

    Every V and every P runs on the same stimuli; V's with identical outputs
    form one group (pre-edge reads included). A group's score is its V count plus
    the number of P's that produce exactly its post-edge outputs; a group whose
    outputs never change ranks below every other. With lint=True a group whose every V has a
    SHARP_LINT warning ranks below the clean ones next, and the group's first clean V is
    returned. Returns (v_index, p_index or None, score), or None if no V simulates.
    """
    inputs, outputs = parse_ports(ref_sv)
    has_clk = any(n.lower() == 'clk' for n, _ in inputs)
    resets = [(n, w, is_active_low(n)) for n, w in inputs if is_reset(n) and n.lower() != 'clk']
    stimuli = gen_stimuli(inputs, num_tests, seed, resets, codes)

    def run(sim, code):
        out, err = sim(code, inputs, outputs, stimuli, has_clk, resets)
        return None if err else out

    # Identical code gives identical output, so each distinct text is simulated once, in parallel.
    vs, ps = sorted(set(v_codes)), sorted(set(p_codes))
    with ThreadPoolExecutor(max_workers=8) as pool:
        v_out = dict(zip(vs, pool.map(lambda c: run(simulate_verilog, normalize_module_name(c)), vs)))
        p_out = dict(zip(ps, pool.map(lambda c: run(simulate_python, c), ps)))
    groups, group_out, stuck = {}, {}, {}  # signature -> V indices / its outputs / outputs never move
    for i, c in enumerate(v_codes):
        if v_out[c] is not None:
            s = json.dumps(v_out[c], sort_keys=True)
            groups.setdefault(s, []).append(i)
            group_out[s] = v_out[c]
            stuck[s] = bool(inputs) and len({json.dumps(r, sort_keys=True) for r in v_out[c]}) == 1
    if not groups:
        return None
    # A P backs a group if it agrees on every post-edge output, by the same rule as cross_verify.
    backs = {s: [p_out[c] is not None and not mismatched_cells(group_out[s], p_out[c], outputs)[0]
                 for c in p_codes] for s in groups}
    votes = lambda s: len(groups[s]) + sum(backs[s])
    with ThreadPoolExecutor(max_workers=8) as pool:
        sharp = dict(zip(vs, pool.map(lint_sharp, vs))) if lint else dict.fromkeys(vs, False)
    clean = {s: [i for i in groups[s] if not sharp[v_codes[i]]] for s in groups}
    # Outputs that never move although the module has inputs mean a stuck design (every such saved
    # pick in runs 1/10/11/12 was wrong), so it loses to any group whose outputs move.
    # Ties go to the group with more V's, then to the earliest candidate.
    best = max(groups, key=lambda s: (not stuck[s], bool(clean[s]), votes(s), len(groups[s]), -groups[s][0]))
    p_idx = next((j for j, ok in enumerate(backs[best]) if ok), None)
    return (clean[best] or groups[best])[0], p_idx, votes(best)


def cross_verify(ref_sv, dut_sv, dut_py, num_tests=30, seed=42, codes=()):
    """Run dut_sv and dut_py on identical random stimuli and compare outputs.

    Arguments
    ---------
    ref_sv     : Verilog source whose port list defines the interface. Its body
                 is NOT evaluated -- only port names / widths are read.
    dut_sv     : Verilog source produced by the Verilog agent.
    dut_py     : Python source produced by the Python reference-model agent.
    num_tests  : Number of random input vectors to apply (plus a reset-pulse tail).
    seed       : RNG seed for reproducibility.
    codes      : Values to mix into the stimulus, e.g. spec_codes(spec).

    Returns
    -------
    dict with keys:
      match_rate     : float in [0, 1]; fraction of (test, output_signal) cells
                       that agreed across the two implementations.
      mismatches     : up to 5 example (test, signal, vlog, py, inputs) records.
      sv_error       : compile/simulate error from the Verilog side, or None.
      py_error       : execute error from the Python side, or None.
      num_tests, total_checks, mismatched, has_clk, meta_error
    """
    inputs, outputs = parse_ports(ref_sv)
    if not outputs:
        return {"match_rate": 0.0, "mismatches": [], "sv_error": None,
                "py_error": None, "num_tests": 0, "has_clk": False,
                "meta_error": "no output ports parsed"}
    has_clk = any(n.lower() == 'clk' for n, _ in inputs)
    resets = [(n, w, is_active_low(n)) for n, w in inputs
              if is_reset(n) and n.lower() != 'clk']
    stimuli = gen_stimuli(inputs, num_tests, seed, resets, codes)
    num_tests = len(stimuli)
    dut_sv = normalize_module_name(dut_sv)
    sv_out, sv_err = simulate_verilog(dut_sv, inputs, outputs, stimuli, has_clk, resets)
    if sv_err:
        return {"match_rate": 0.0, "mismatches": [], "sv_error": sv_err,
                "py_error": None, "num_tests": num_tests, "has_clk": has_clk}
    py_out, py_err = simulate_python(dut_py, inputs, outputs, stimuli, has_clk, resets)
    if py_err:
        return {"match_rate": 0.0, "mismatches": [], "sv_error": None,
                "py_error": py_err, "num_tests": num_tests, "has_clk": has_clk}
    bad, total = mismatched_cells(sv_out, py_out, outputs)
    mismatched = len(bad)
    names = [n for n, _ in outputs]
    mismatches = []
    for i, oname in sorted(bad, key=lambda c: (c[0], names.index(c[1])))[:5]:  # test order, then port order, as before
        mismatches.append({
            "test": i, "signal": oname,
            "verilog": sv_out[i].get(oname), "python": py_out[i].get(oname),
            "inputs": stimuli[i],
            # the cycles just before, for feedback on sequential designs
            "history": [{"test": j, "inputs": stimuli[j],
                         "verilog": {n: sv_out[j].get(n) for n in names},
                         "python": {n: py_out[j].get(n) for n in names}}
                        for j in range(max(0, i - 4), i)] if has_clk else [],
        })
    match_rate = 1.0 - (mismatched / total) if total > 0 else 0.0
    return {"match_rate": match_rate, "mismatches": mismatches,
            "sv_error": None, "py_error": None,
            "num_tests": num_tests, "total_checks": total,
            "mismatched": mismatched, "has_clk": has_clk}
