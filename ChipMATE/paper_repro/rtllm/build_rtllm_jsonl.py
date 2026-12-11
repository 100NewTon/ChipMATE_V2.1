"""Build examples/rtllm_v2.jsonl from a local copy of the RTLLM v2.0 benchmark.

Usage: python3 build_rtllm_jsonl.py <path/to/RTLLM> [output.jsonl]

One line per design: task_id (design folder name), question (design_description.txt,
verbatim), ref_sv (verified_*.v), and for official grading module_name (from the
makefile), testbench (testbench.v) and tb_files (data files the testbench reads).
The reference is re-ordered so the top module
comes first, because both the scorer and chipmate read the first module; the
`timescale line is kept and the code itself is unchanged.
"""
import glob, json, os, re, shutil, subprocess, sys, tempfile

# RTLLM's testbenches target VCS. These two edits let iverilog -g2012 compile them without
# changing what they check: an instance named `checker` (a SystemVerilog keyword) in
# freq_divbyeven, and an unpacked array initialised with {...} instead of '{...} in ring_counter.
TB_FIXES = [(r'\)\s*checker\s*\(', ') checker_inst ('),
            (r'(\[\s*0\s*:\s*\d+\s*\]\s*=\s*)\{', r"\1'{")]

MODULE_RE = re.compile(r'^[ \t]*module\b[\s\S]*?\bendmodule\b', re.M)


def strip_comments(s):
    return re.sub(r'/\*[\s\S]*?\*/', '', re.sub(r'//[^\n]*', '', s))


def top_first(src):
    blocks = MODULE_RE.findall(src)
    names = [re.search(r'module\s+(\w+)', strip_comments(b)).group(1) for b in blocks]
    # The top module is the one no other module instantiates.
    tops = [n for n in names
            if not any(re.search(rf'\b{n}\b', strip_comments(b)) for m, b in zip(names, blocks) if m != n)]
    assert len(tops) == 1, f'expected one top module, found {tops} in {names}'
    order = sorted(range(len(blocks)), key=lambda i: names[i] != tops[0])
    ts = re.search(r'^`timescale[^\n]*\n', src, re.M)
    return (ts.group(0) if ts else '') + '\n\n'.join(blocks[i] for i in order) + '\n', tops[0]


def compiles(ref_sv, top):
    with tempfile.TemporaryDirectory() as td:
        open(f'{td}/ref.v', 'w').write(ref_sv)
        r = subprocess.run(['iverilog', '-g2012', '-o', f'{td}/a.out', '-s', top, f'{td}/ref.v'],
                           capture_output=True, text=True, timeout=30)
        return r.returncode == 0, r.stderr.strip()[:300]


def main():
    root = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, '..', '..', 'examples', 'rtllm_v2.jsonl')
    descs = sorted(d for d in glob.glob(os.path.join(root, '**', 'design_description.txt'), recursive=True)
                   if '/_chatgpt' not in d)  # _chatgpt35/_chatgpt4 hold model outputs, not designs
    rows = []
    for d in descs:
        folder = os.path.dirname(d)
        refs = glob.glob(os.path.join(folder, 'verified_*.v'))
        assert len(refs) == 1, f'{folder}: expected one verified_*.v, found {refs}'
        ref_sv, top = top_first(open(refs[0]).read())
        if shutil.which('iverilog'):
            ok, err = compiles(ref_sv, top)
            assert ok, f'{folder}: reordered reference does not compile: {err}'
        question = open(d).read().strip()
        # The spec's module name is what testbench.v instantiates (the makefile's TEST_DESIGN is wrong for 3 designs).
        module_name = re.search(r'Module name:\s*(\w+)', question).group(1)
        testbench = open(os.path.join(folder, 'testbench.v')).read()
        for pat, rep in TB_FIXES:
            testbench = re.sub(pat, rep, testbench)
        assert re.search(rf'^\s*{module_name}\b', testbench, re.M), f'{folder}: testbench does not instantiate {module_name}'
        # Data files some testbenches read at run time ($readmemh / $fopen).
        tb_files = {f: open(os.path.join(folder, f)).read() for f in sorted(os.listdir(folder))
                    if f not in ('testbench.v', 'makefile', 'design_description.txt') and not f.startswith('verified_')}
        rows.append({'task_id': os.path.basename(folder),
                     'question': question,
                     'ref_sv': ref_sv,
                     'module_name': module_name,  # name the official testbench instantiates
                     'testbench': testbench,
                     'tb_files': tb_files})
    assert len(rows) == 50, f'RTLLM v2.0 has 50 designs, found {len(rows)}'
    assert len({r['task_id'] for r in rows}) == 50, 'duplicate task_id'
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'wrote {len(rows)} problems to {os.path.abspath(out)}')


if __name__ == '__main__':
    main()
