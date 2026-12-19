"""Grade a candidate with the benchmark's own testbench, under iverilog.

VerilogEval v2: same command and pass rule as NVlabs/verilog-eval (Makefile.in and
scripts/sv-iv-analyze): `iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb`,
candidate + <task>_test.sv + <task>_ref.sv, 30 s run limit; pass iff the log has no
"error", no TIMEOUT, and a line `Mismatches: 0 in N samples`.

RTLLM v2: the design's testbench.v with the candidate renamed to the module name the
testbench instantiates; pass iff it prints "Your Design Passed". RTLLM's own runner
uses VCS with -timescale=1ns/1ns; here a 1ns/1ns `timescale is put first instead.
RTLLM's runner accepts any "pass"/"Pass" in the output; matching the full message is
stricter so a candidate cannot pass by printing the word.
"""
import os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from chipmate.cross_verify import run_tool  # noqa: E402


def _strip_comments(s):
    return re.sub(r'/\*[\s\S]*?\*/', '', re.sub(r'//[^\n]*', '', s))


def rename_top(code, name):
    """Rename the candidate's top module (the one no other module instantiates) to `name`."""
    c = _strip_comments(code)
    names = re.findall(r'\bmodule\s+(\w+)', c)
    if not names:
        return None
    # A name used only in its own `module X` (and optional `endmodule : X`) is not instantiated.
    tops = [n for n in names if len(re.findall(rf'\b{n}\b', c)) == 1 + len(re.findall(rf'endmodule\s*:\s*{n}\b', c))]
    top = tops[0] if tops else names[0]
    if top == name:
        return code
    code = re.sub(rf'^(\s*)module\s+{top}\b', rf'\1module {name}', code, count=1, flags=re.M)
    return re.sub(rf'endmodule\s*:\s*{top}\b', f'endmodule : {name}', code)


def _run(td, compile_cmd, timeout):
    """Compile then simulate in td. Returns (compiled_ok, log, timed_out)."""
    try:
        c = run_tool(compile_cmd, 60, cwd=td)
    except subprocess.TimeoutExpired:
        return False, 'compile timeout', True
    log = c.stdout + c.stderr
    if c.returncode != 0:
        return False, log, False
    try:
        s = subprocess.run(['vvp', '-n', 'sim'], cwd=td, capture_output=True, text=True, errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired:
        return True, log + '\nTIMEOUT', True
    return True, log + s.stdout + s.stderr, False


def score_vev2(candidate, test_sv, ref_sv, timeout=30):
    code = rename_top(candidate or '', 'TopModule')
    if not code:
        return 'no_code'
    # Waveform dumping does not affect the verdict, and its $dumpvars names tb_mismatch
    # before declaring it, which iverilog 13 rejects (VerilogEval supports only v12).
    test_sv = re.sub(r'^\s*\$dump(file|vars)\b[^;]*;', '', test_sv, flags=re.M)
    with tempfile.TemporaryDirectory() as td:
        for fn, text in (('cand.sv', code), ('test.sv', test_sv), ('ref.sv', ref_sv)):
            with open(os.path.join(td, fn), 'w') as f:
                f.write(text)
        ok, log, timed_out = _run(td, ['iverilog', '-Wall', '-Winfloop', '-Wno-timescale', '-g2012',
                                       '-s', 'tb', '-o', 'sim', 'cand.sv', 'test.sv', 'ref.sv'], timeout)
    if timed_out:
        return 'timeout'
    if not ok or 'error' in log:
        return 'compile_fail'
    return 'pass' if re.search(r'^Mismatches: 0 in \d+ samples$', log, re.M) else 'mismatch'


def score_rtllm(candidate, module_name, testbench, tb_files=None, timeout=30):
    code = rename_top(candidate or '', module_name)
    if not code:
        return 'no_code'
    with tempfile.TemporaryDirectory() as td:
        files = {'timescale.v': '`timescale 1ns/1ns\n', 'dut.v': code, 'testbench.v': testbench, **(tb_files or {})}
        for fn, text in files.items():
            with open(os.path.join(td, fn), 'w') as f:
                f.write(text)
        ok, log, timed_out = _run(td, ['iverilog', '-g2012', '-o', 'sim', 'timescale.v', 'dut.v', 'testbench.v'], timeout)
    if not ok:
        return 'timeout' if timed_out else 'compile_fail'
    if re.search(r'Your Design Passed', log):
        return 'pass'
    return 'timeout' if timed_out else 'mismatch'
