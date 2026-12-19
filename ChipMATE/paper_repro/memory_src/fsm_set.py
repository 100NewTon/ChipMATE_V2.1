"""Find the FSMs in the verified memory set and compare their size with VerilogEval v2's FSMs.

The question: are the memory FSMs as hard as the VerilogEval FSMs the 4B pair fails? Size is a free proxy:
states, I/O bits, reference lines and spec length. VerilogEval FSMs are also split by the 4B pair's pass rate
in a finished run (default run 10, 4b_n6t1_vote), so the memory set can be compared with the hard ones.
Usage: python3 -I fsm_set.py [run_dir]   (writes data/memory_src/fsm_report.txt)
"""
import collections, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(HERE, '..', '..')]
from chipmate.cross_verify import parse_ports  # noqa: E402

VE = os.path.join(REPO, 'ChipMATE', 'examples', 'verilogeval_v2.jsonl')
VERIFIED = os.path.join(REPO, 'data', 'memory_src', 'verified_dataset.jsonl')
RUN = os.path.join(REPO, 'ChipMATE', 'paper_repro', 'runs', '4b_n6t1_vote')

SPEC_RE = re.compile(r'state machine|\bfsm\b|finite[- ]state|state diagram|state transition|state table|\bmoore\b|\bmealy\b', re.I)
# A case over a state register; names like `status` or `stage` are not states.
CASE_RE = re.compile(r'\bcase[xz]?\s*\(\s*(\w*state\w*|cs|ps|st|curr?_st|cur_st)\s*\)', re.I)
LABEL_RE = re.compile(r"^\s*((?:[A-Za-z_`][\w`]*|\d*'[bdhoBDHO][\w]+|\d+)(?:\s*,\s*(?:[A-Za-z_`][\w`]*|\d*'[bdhoBDHO][\w]+|\d+))*)\s*:(?!:)")


def strip(code):
    return re.sub(r'/\*[\s\S]*?\*/', '', re.sub(r'//[^\n]*', '', code or ''))


def is_fsm(spec, code):
    """An FSM: the reference has a case over a state register, or the spec names a state machine (not "no state
    machines"). LFSRs and cellular automata say "next state" but are not FSMs, so that phrase is ignored."""
    named = any(not re.search(r'\b(no|not|without|avoid)\b[^.]{0,40}$', spec[:m.start()], re.I) for m in SPEC_RE.finditer(spec))
    return bool(CASE_RE.search(strip(code)) or named)


def n_states(code):
    """Labels of the first case over a state register, nested cases excluded; 0 when there is none."""
    code = strip(code)
    m = CASE_RE.search(code) or re.search(r'\bcase[xz]?\s*\(', code)
    if not m:
        return 0
    depth, labels = 1, set()
    for line in code[m.end():].splitlines():
        depth += len(re.findall(r'\bcase[xz]?\s*\(', line)) - len(re.findall(r'\bendcase\b', line))
        if depth <= 0:
            break
        lm = LABEL_RE.match(line)
        if depth == 1 and lm and not re.match(r'\s*(default|begin|end)\b', line):
            labels |= {x.strip() for x in lm.group(1).split(',')}
    return len(labels)


def features(spec, code):
    ins, outs = parse_ports(strip(code))
    bits = lambda ps: sum(w if isinstance(w, int) else 1 for n, w in ps if n.lower() not in ('clk', 'clock'))
    return dict(states=n_states(code), in_bits=bits(ins), out_bits=bits(outs),
                loc=sum(1 for l in strip(code).splitlines() if l.strip()), spec_chars=len(spec))


def pass_rates(run_dir):
    c = collections.defaultdict(list)
    for l in open(os.path.join(run_dir, 'samples.jsonl')):
        r = json.loads(l)
        c[r['task_id']].append(r['verdict'] == 'pass')
    return {t: sum(v) / len(v) for t, v in c.items()}


def quartiles(xs):
    if not xs:
        return '-'
    q = statistics.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
    return f'{q[0]:6.0f} {q[1]:6.0f} {q[2]:6.0f}'


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else RUN
    rates = pass_rates(run)
    ve = [json.loads(l) for l in open(VE)]
    ve_fsm = [p for p in ve if is_fsm(p['question'], p['ref_sv'])]
    groups = collections.OrderedDict()
    groups['VerilogEval FSMs, all'] = [features(p['question'], p['ref_sv']) for p in ve_fsm]
    groups['  4B pass rate >= 50%'] = [features(p['question'], p['ref_sv']) for p in ve_fsm if rates.get(p['task_id'], 0) >= .5]
    groups['  4B pass rate < 50%'] = [features(p['question'], p['ref_sv']) for p in ve_fsm if rates.get(p['task_id'], 0) < .5]
    mem = [it for it in map(json.loads, open(VERIFIED)) if is_fsm(it['spec'], it['verilog'])]
    groups['Memory FSMs, all'] = [features(it['spec'], it['verilog']) for it in mem]
    for src in sorted({it['source'] for it in mem}):
        groups[f'  {src}'] = [features(it['spec'], it['verilog']) for it in mem if it['source'] == src]

    keys = ('states', 'in_bits', 'out_bits', 'loc', 'spec_chars')
    lines = [f'run for pass rates: {run}',
             f'VerilogEval FSMs: {len(ve_fsm)} of {len(ve)}; memory FSMs: {len(mem)} of the verified set',
             'quartiles (25th / median / 75th) per group; states counts only designs with a case over the state (one-hot FSMs written as logic have none)', f'{"group":28s} {"n":>4s}  ' + '  '.join(f'{k:^20s}' for k in keys)]
    for g, fs in groups.items():
        lines.append(f'{g:28s} {len(fs):4d}  ' + '  '.join(f'{quartiles([f[k] for f in fs if f[k] or k != "states"]):20s}' for k in keys))
    hard = groups['  4B pass rate < 50%']
    if hard:
        s, loc = statistics.median(f['states'] for f in hard), statistics.median(f['loc'] for f in hard)
        big = sum(f['states'] >= s and f['loc'] >= loc for f in groups['Memory FSMs, all'])
        lines.append(f'memory FSMs at least as large as the median hard VerilogEval FSM (states >= {s:.0f} and '
                     f'reference lines >= {loc:.0f}): {big} of {len(mem)}')
    lines.append('hard VerilogEval FSMs: ' + ', '.join(f'{p["task_id"]} ({rates.get(p["task_id"], 0):.0%})'
                                                        for p in ve_fsm if rates.get(p['task_id'], 0) < .5))
    out = '\n'.join(lines) + '\n'
    open(os.path.join(REPO, 'data', 'memory_src', 'fsm_report.txt'), 'w').write(out)
    print(out)


if __name__ == '__main__':
    main()
