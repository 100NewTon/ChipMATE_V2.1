"""Write data/memory_src/verified_dataset.jsonl: the memory items whose reference has independent evidence.

`evidence` per item:
  own_tb         VeriCoder: the reference passes its own testbench, and that testbench rejects a design
                 whose outputs are stuck at 0 or stuck at 1, so it really checks outputs
  rtllm_tb       RTLLM v2: passes the benchmark's self-checking testbench
  benchmark_ref  ChipBench Verilog Gen: the benchmark's own reference (its build check compared it with itself)
  equiv_second   VeriThoughts / ChipBench Ref Model Gen: a second design written from the spec alone (the
                 dataset's generated_verilog / r1_response) matches the reference on 300 cross-verify vectors
                 with reset pulses, with outputs that change and hold no X
Everything else (weak testbenches, compile-only items without a matching second design, PyHDL-Eval) is left out.
Items keep their memory_dataset.jsonl fields with tier set to 'verified', so chipmate.memory.Library can load the
file as it is (and still holds out the dev slice).
Usage: python3 -I build_verified_set.py   (about 30-40 min on the Mac; needs iverilog and data/memory_src/raw/)
"""
import collections, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..')]
from build_memory_dataset import OUT, RAW, run_tb  # noqa: E402
from chipmate.cross_verify import (gen_stimuli, is_active_low, is_reset, parse_ports,  # noqa: E402
                                   simulate_verilog, spec_codes)

GOOD = ('own_tb', 'rtllm_tb', 'benchmark_ref', 'equiv_second')


def top_module(code):
    """The module no other module instantiates (the last such one), else the first module."""
    mods = re.findall(r'\bmodule\s+(\w+)', code)
    inner = {m for m in mods if re.search(rf'^\s*{m}\b\s*(#\s*\(.*?\))?\s*\w+\s*\(', code, re.M | re.S)}
    tops = [m for m in mods if m not in inner]
    return tops[-1] if tops else (mods[0] if mods else None)


def stuck(code, top, value):
    """`code` with module `top`'s body cut to its declarations and every output tied to all-`value` bits."""
    m = re.search(rf'\bmodule\s+{top}\b.*?\)\s*;(.*?)\bendmodule\b', code, re.S)
    if not m:
        return None
    _, outs = parse_ports(code[m.start():m.end()])
    if not outs:
        return None
    decls = re.findall(r'(?:^|(?<=;))\s*((?:input|output|inout|parameter|localparam)\b[^;]*;)', m.group(1), re.M)
    body = [d.strip() for d in decls] + [f"assign {n} = '{value};" for n, _ in outs]
    return code[:m.start(1)] + '\n' + '\n'.join(body) + '\n' + code[m.end(1):]


def own_tb_evidence(ref, tb):
    if run_tb(ref, tb) != 'pass':
        return 'reference_fails_tb'
    mods = re.findall(r'\bmodule\s+(\w+)', ref)
    top = next((m for m in mods if re.search(rf'\b{m}\s*(#\s*\(.*?\))?\s*\w+\s*\(', tb, re.S)), None) or top_module(ref)
    seen = set()
    for v in '01':
        mut = stuck(ref, top, v)
        if mut is None:
            return 'no_mutant'
        r = run_tb(mut, tb, timeout=10)
        if r not in ('pass', 'compile_fail'):  # a mismatch, fatal or hang means the testbench caught it
            return 'own_tb'
        seen.add(r)
    return 'weak_tb' if 'pass' in seen else 'mutant_compile_fail'


def equivalent(ref, second, spec):
    """True when `second` matches `ref` on the cross-verify stimulus, with outputs that change and hold no X."""
    top = top_module(ref)
    if not top or not re.search(rf'\bmodule\s+{top}\b', second):
        return False
    a, b = (re.sub(rf'\bmodule\s+{top}\b', 'module TopModule', c, count=1) for c in (ref, second))
    seg = a[a.index('module TopModule'):]
    ins, outs = parse_ports(seg[:seg.find('endmodule')])
    if not outs:
        return False
    has_clk = any(n.lower() in ('clk', 'clock') for n, _ in ins)
    resets = [(n, w, is_active_low(n)) for n, w in ins if is_reset(n) and n.lower() not in ('clk', 'clock')]
    stim = gen_stimuli(ins, 300, 7, resets, spec_codes(spec))
    oa, ea = simulate_verilog(a, ins, outs, stim, has_clk, resets)
    if ea:
        return False
    ob, eb = simulate_verilog(b, ins, outs, stim, has_clk, resets)
    if eb or oa != ob:
        return False
    keys = set().union(*oa)
    return bool(keys) and all(len(d) == len(keys) for d in oa) and any(len({d[k] for d in oa}) > 1 for k in keys)


def second_designs():
    """Spec-only second design per item id, from the sources that ship one."""
    out = {}
    for i, l in enumerate(open(f'{RAW}/verithoughts/hf_complete_trainset.jsonl')):
        out[f'verithoughts/{i}'] = json.loads(l)['generated_verilog'] or ''
    for l in open(f'{RAW}/chipbench/Ref Model Gen/data.jsonl'):
        r = json.loads(l)
        x = r['r1_response'][0] if isinstance(r['r1_response'], list) else r['r1_response']
        blocks = re.findall(r'```(?:verilog|systemverilog|sv)?\s*\n(.*?)```', x['content'], re.S)
        out[f'chipbench_refmodel/{r["problem_id"]}'] = blocks[-1] if blocks else x['content']
    return out


def main():
    items = [json.loads(l) for l in open(f'{OUT}/memory_dataset.jsonl')]
    second = second_designs()

    def evidence(it):
        s, ok = it['source'], it['check'] == 'pass'
        if s == 'vericoder_rtlcoder' and ok and it.get('test'):
            return own_tb_evidence(it['verilog'], it['test'])
        if s == 'rtllm_v2' and ok:
            return 'rtllm_tb'
        if s == 'chipbench_gen' and ok:
            return 'benchmark_ref'
        if it['id'] in second and it.get('verilog'):
            try:
                return 'equiv_second' if equivalent(it['verilog'], second[it['id']], it['spec']) else 'second_differs'
            except TypeError:  # shortcut: parse_ports gives non-integer widths for some parameterised ports; fix there
                return 'harness_error'
        return 'no_evidence'

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        ev = list(pool.map(evidence, items, chunksize=16))
    n = 0
    with open(f'{OUT}/verified_dataset.jsonl', 'w') as f:
        for it, e in zip(items, ev):
            if e in GOOD:
                f.write(json.dumps(dict(it, tier='verified', evidence=e)) + '\n')
                n += 1
    by = collections.Counter((it['source'], e) for it, e in zip(items, ev))
    lines = [f'verified_dataset.jsonl: {n} of {len(items)} memory items', 'source / evidence counts:']
    lines += [f'  {s:20s} {e:20s} {c:6d}' for (s, e), c in sorted(by.items())]
    open(f'{OUT}/verified_report.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
