"""Find library items that compute the same Boolean function as a combinational VerilogEval problem.

Catches copied K-maps / truth tables / waveform circuits whose wording was changed. Exhaustive simulation with
iverilog (<= MAX_IN input bits), then each output bit is compared as a function, allowing any reordering of inputs.
Symmetric functions (AND/OR/XOR/majority...) are textbook, so they are reported separately and not flagged.
Usage: python3 -I function_match.py   -> data/memory_src/function_match.txt (review by hand, then extend manual_leaks.txt)
"""
import itertools, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from chipmate.cross_verify import run_tool  # noqa: E402
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MAX_IN = 8
CLOCKS = {'clk', 'clock', 'clk_i', 'CLK'}


def strip(sv):
    return re.sub(r'/\*[\s\S]*?\*/', '', re.sub(r'//[^\n]*', '', sv))


def modules(sv):
    """[(name, [(dir, name, width)])] for each module; ANSI and non-ANSI port declarations."""
    out = []
    for m in re.finditer(r'\bmodule\s+(\w+)\s*(#\s*\(.*?\))?\s*\((.*?)\)\s*;(.*?)\bendmodule', strip(sv), re.S):
        if m.group(2):
            continue  # parameterised: widths may depend on parameters
        decl = re.sub(r'\b(input|output|inout)\b', r';\1', m.group(3)) + ';' + m.group(4)
        ports = []
        for d in re.finditer(r'\b(input|output)\s+(?:wire|reg|logic)?\s*(?:signed\s*)?(?:\[\s*(\d+)\s*:\s*(\d+)\s*\])?\s*([\w\s,]+?)\s*[;)]', decl):
            w = abs(int(d.group(2)) - int(d.group(3))) + 1 if d.group(2) else 1
            for n in re.split(r'\s*,\s*', d.group(4).strip()):
                if re.fullmatch(r'[A-Za-z_]\w*', n) and n not in {'wire', 'reg', 'logic'}:
                    ports.append((d.group(1), n, w))
        if ports:
            out.append((m.group(1), ports))
    return out


def truth_tables(sv, name, ports):
    """{output_bit_name: int truth table over the concatenated input bits} or None."""
    ins = [p for p in ports if p[0] == 'input']
    outs = [p for p in ports if p[0] == 'output']
    n = sum(w for _, _, w in ins)
    if not outs or not 1 <= n <= MAX_IN or any(p[1] in CLOCKS for p in ins):
        return None
    obits = [(nm, i, w) for _, nm, w in outs for i in range(w)]
    tb = ['module tb;', f'reg [{n - 1}:0] v; integer k;']
    tb += [f'wire [{w - 1}:0] {nm};' for _, nm, w in outs]
    conns, lo = [f'.{nm}({nm})' for _, nm, _ in outs], 0
    for _, nm, w in ins:  # inputs packed into v, first-declared input in the low bits
        conns.append(f'.{nm}(v[{lo + w - 1}:{lo}])')
        lo += w
    tb.append(f'{name} dut({", ".join(conns)});')
    tb.append(f'initial begin for (k = 0; k < {1 << n}; k = k + 1) begin v = k; #1; $display("%b", {{' +
              ', '.join(f'{nm}[{i}]' if w > 1 else nm for nm, i, w in obits) + '}); end $finish; end endmodule')
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/a.v', 'w').write(sv + '\n' + '\n'.join(tb))
        try:
            if run_tool(['iverilog', '-g2012', '-s', 'tb', '-o', f'{d}/a', f'{d}/a.v'], 20).returncode:
                return None
            r = subprocess.run(['vvp', '-n', f'{d}/a'], capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return None
    rows = [l.strip() for l in r.stdout.splitlines() if re.fullmatch(r'[01xz]+', l.strip())]
    if len(rows) != 1 << n:
        return None
    tabs = {}
    for j, (nm, i, w) in enumerate(obits):
        col = [row[j] for row in rows]
        if all(c in '01' for c in col):
            tabs[f'{nm}[{i}]' if w > 1 else nm] = sum(1 << k for k, c in enumerate(col) if c == '1')
    return n, tabs


def permuted(t, n, perm):
    return sum(1 << sum(((k >> i) & 1) << perm[i] for i in range(n)) for k in range(1 << n) if (t >> k) & 1)


def signature(t, n):
    """Invariant under input reordering: (popcount, sorted per-input cofactor weights)."""
    return bin(t).count('1'), tuple(sorted(sum((t >> k) & 1 for k in range(1 << n) if (k >> i) & 1) for i in range(n)))


def symmetric(t, n):
    w = {}
    for k in range(1 << n):
        if w.setdefault(bin(k).count('1'), (t >> k) & 1) != (t >> k) & 1:
            return False
    return True


def depends_on_all(t, n):
    return all(any(((t >> k) & 1) != ((t >> (k ^ (1 << i))) & 1) for k in range(1 << n)) for i in range(n))


def tables_of(sv):
    res = []
    for name, ports in modules(sv):
        tt = truth_tables(sv, name, ports)
        if tt:
            res.append((name, tt))
    return res


def main():
    ve = {}
    for l in open(os.path.join(REPO, 'ChipMATE', 'examples', 'verilogeval_v2.jsonl')):
        r = json.loads(l)
        for name, (n, tabs) in tables_of(r['ref_sv']):
            for o, t in tabs.items():
                if depends_on_all(t, n) and n >= 2:
                    ve.setdefault((n, signature(t, n)), []).append((r['task_id'], o, t, symmetric(t, n)))
    print(f'{sum(map(len, ve.values()))} VerilogEval output functions', file=sys.stderr)
    items = [json.loads(l) for l in open(os.path.join(REPO, 'data', 'memory_src', 'memory_dataset.jsonl'))]
    items = [i for i in items if i.get('verilog')]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        all_tabs = list(pool.map(lambda i: tables_of(i['verilog']), items, chunksize=8))
    hits, sym = [], []
    for it, mods in zip(items, all_tabs):
        for name, (n, tabs) in mods:
            for o, t in tabs.items():
                for tid, vo, vt, is_sym in ve.get((n, signature(t, n)), []):
                    if any(permuted(t, n, p) == vt for p in itertools.permutations(range(n))):
                        (sym if is_sym else hits).append(f'{it["id"]} {name}.{o} == {tid}.{vo} (n={n})')
    n_sim = sum(1 for m in all_tabs if m)
    lines = [f'simulated {n_sim} of {len(items)} items (<= {MAX_IN} input bits, no clock, parseable)',
             f'NON-symmetric matches (likely copies; review by hand): {len(hits)}'] + sorted(set(hits)) + \
            [f'symmetric matches (AND/OR/XOR/majority-type, textbook; not flagged): {len(sym)}']
    open(os.path.join(REPO, 'data', 'memory_src', 'function_match.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:60]))


if __name__ == '__main__':
    # self-checks: AND of (a,b) equals itself with inputs swapped; a&~b is not symmetric, a^b is
    t = 0b0010  # k=1 (a=1,b=0) -> 1 : a & ~b with bit0=a
    assert permuted(t, 2, (1, 0)) == 0b0100 and not symmetric(t, 2) and symmetric(0b0110, 2)
    tt = tables_of('module m(input a, input [1:0] b, output y); assign y = a & b[1]; endmodule')
    assert tt and tt[0][1][0] == 3 and tt[0][1][1]['y'] == sum(1 << k for k in range(8) if (k & 1) and (k >> 2) & 1), tt
    main()
