"""Build the memory-creation dataset: every source problem except VerilogEval, checked and decontaminated.

Sources (downloaded into data/memory_src/raw/, see data/memory_src/README.md):
  VeriCoder-RTLCoder, VeriThoughts train, ChipBench (Verilog Gen + Ref Model Gen), RTLLM v2, PyHDL-Eval.
Steps:
  1. Load every item as (spec, reference Verilog, testbench).
  2. Check the reference: run it against its own testbench where one exists, else compile it.
  3. Decontaminate against VerilogEval v2 (original and reworded specs, reference designs):
     drop if spec ROUGE-L F1 > 0.5 (CodeV-R1's rule) or code token Jaccard > 0.8 (ACE-RTL's rule).
  4. Drop exact duplicate specs; write memory_dataset.jsonl, dropped.jsonl and report.txt.
Usage: python3 -I build_memory_dataset.py   (about 10-20 min on the Mac; needs iverilog)
"""
import collections, glob, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
from official_tb import score_vev2, score_rtllm  # noqa: E402

RAW = os.path.join(REPO, 'data', 'memory_src', 'raw')
OUT = os.path.join(REPO, 'data', 'memory_src')
EX = os.path.join(REPO, 'ChipMATE', 'examples')
SPEC_ROUGE, CODE_JACCARD = 0.5, 0.8
# Paraphrased HDLBits items (e.g. a reworded Lemmings FSM) pass both thresholds but keep the original port names.
PORT_SHARED = 3                    # drop if >= this many distinctive port names match one VerilogEval problem
PORT_MAX_VE_PROBLEMS = 4           # a name used by more VerilogEval problems is generic (clk, areset, ...)
MANUAL = [l.rstrip('\n').split('|', 1) for l in open(os.path.join(HERE, 'manual_leaks.txt'))
          if l.strip() and not l.startswith('#')]
PORT_GENERIC = re.compile(r'(data|in|out|sel|din|dout|en|q|d|x|y|z|a|b|c|s)_?\d*|sum|cin|cout|carry')
# Grader check found these RTLLM references failing their own testbench.
RTLLM_BAD_REFS = {'radix2_div', 'ring_counter', 'clkgenerator'}

# VerilogEval boilerplate: shared by all 156 specs, says nothing about the design.
VE_BOILER = [r'I would like you to implement a module named TopModule with the following\s+interface\.',
             r'All input and output ports are one bit unless otherwise\s+specified\.',
             r'Implement a Verilog module named TopModule with the following\s+interface\.',
             r'---\s+Note: the above describes the complete module behavior\..*$']


def words(s):
    return re.findall(r'[a-z0-9_]+', s.lower())


def code_tokens(s):
    s = re.sub(r'/\*[\s\S]*?\*/', '', re.sub(r'//[^\n]*', '', s))
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[sS]?[bBhHdDoO][0-9a-fA-FxXzZ_]+|\d+|[^\sA-Za-z0-9_]", s))


def port_names(sv):
    hdr = re.search(r'module\s+\w+\s*(?:#\s*\(.*?\))?\s*\((.*?)\)\s*;', sv, re.S)
    names = set(re.findall(r'[A-Za-z_]\w*', hdr.group(1))) if hdr else set()
    names |= set(re.findall(r'\b(?:input|output|inout)\b[^;)]*?([A-Za-z_]\w*)\s*[,;)]', sv))
    return names - {'input', 'output', 'inout', 'wire', 'reg', 'logic', 'signed'}


def manual_leak(it):
    """VerilogEval task this item was hand-matched to (manual_leaks.txt), or None."""
    for tid, p in MANUAL:
        if (it['id'] == p[3:]) if p.startswith('ID:') else re.search(p, it['spec'], re.I):
            return tid
    return None


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def f1(overlap, la, lb):
    return 0.0 if not overlap else 2 * overlap / (la + lb)


def rouge_l(a, b, ca, cb):
    # Bag overlap bounds the LCS from above, so most pairs skip the quadratic LCS.
    if f1(sum((ca & cb).values()), len(a), len(b)) <= SPEC_ROUGE:
        return 0.0
    return f1(lcs(a, b), len(a), len(b))


def run_tb(code, test, timeout=20):
    """Generic Verilog testbench run (VeriCoder): pass = compiles, exits 0, prints no error/fail/mismatch/fatal."""
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, 'dut.sv'), 'w').write(code)
        open(os.path.join(td, 'tb.sv'), 'w').write(test)
        c = subprocess.run(['iverilog', '-g2012', '-o', 'sim', 'tb.sv', 'dut.sv'], cwd=td,
                           capture_output=True, text=True, timeout=60)
        if c.returncode:
            return 'compile_fail'
        try:
            s = subprocess.run(['vvp', '-n', 'sim'], cwd=td, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 'timeout'
        out = s.stdout + s.stderr
        # $fatal prints "FATAL" and exits 1, which the words alone missed
        return 'mismatch' if s.returncode or re.search(r'error|fail|mismatch|timeout|fatal', out, re.I) else 'pass'


def compiles(code):
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, 'dut.sv'), 'w').write(code)
        c = subprocess.run(['iverilog', '-g2012', '-o', 'sim', 'dut.sv'], cwd=td,
                           capture_output=True, text=True, timeout=60)
        return 'compiles' if c.returncode == 0 else 'compile_fail'


def load_sources():
    items = []
    for i, l in enumerate(open(f'{RAW}/vericoder_rtlcoder/expanded_rtlcoder_10k.jsonl')):
        r = json.loads(l)
        items.append(dict(id=f'vericoder_rtlcoder/{i}', source='vericoder_rtlcoder', spec=r['Instruction'].strip(),
                          verilog=r['canonical_solution'], test=r['test'] or None, check_kind='own_tb' if r['test'] else 'compile'))
    for i, l in enumerate(open(f'{RAW}/verithoughts/hf_complete_trainset.jsonl')):
        r = json.loads(l)
        if r['question'].strip():
            items.append(dict(id=f'verithoughts/{i}', source='verithoughts', spec=r['question'].strip(),
                              verilog=r['ground_truth'], test=None, check_kind='compile'))
    for d in ['dataset_self_contain', 'dataset_not_self_contain', 'dataset_cpu_ip']:
        for p in sorted(glob.glob(f'{RAW}/chipbench/Verilog Gen/{d}/*_prompt.txt')):
            stem = p[:-len('_prompt.txt')]
            items.append(dict(id=f'chipbench_gen/{d}/{os.path.basename(stem)}', source='chipbench_gen',
                              spec=open(p).read().strip(), verilog=open(stem + '_ref.sv').read(),
                              test=open(stem + '_test.sv').read(), check_kind='vev2_tb'))
    for l in open(f'{RAW}/chipbench/Ref Model Gen/data.jsonl'):
        r = json.loads(l)
        spec = next(m['content'] for m in r['question'] if m['role'] == 'user')
        items.append(dict(id=f'chipbench_refmodel/{r["problem_id"]}', source='chipbench_refmodel', spec=spec.strip(),
                          verilog=r['ground_truth'][0]['content'], test=None, check_kind='compile'))
    for l in open(f'{EX}/rtllm_v2.jsonl'):
        r = json.loads(l)
        items.append(dict(id=f'rtllm_v2/{r["task_id"]}', source='rtllm_v2', spec=r['question'].strip(),
                          verilog=r['ref_sv'], test=r['testbench'], check_kind='rtllm_tb',
                          _rtllm=(r['module_name'], r.get('tb_files'))))
    for p in sorted(glob.glob(f'{RAW}/pyhdl_eval/dataset/*_prompt.txt')):
        stem = p[:-len('_prompt.txt')]
        items.append(dict(id=f'pyhdl_eval/{os.path.basename(stem)}', source='pyhdl_eval', spec=open(p).read().strip(),
                          verilog=None, test=open(stem + '_test.v').read(), check_kind='none'))
    return items


def check(it):
    k = it['check_kind']
    try:
        if k == 'own_tb':
            v = run_tb(it['verilog'], it['test'])
        elif k == 'vev2_tb':
            v = score_vev2(it['verilog'], it['test'], it['verilog'])
            # shortcut: a multi-module reference used as both candidate and ref declares its submodules
            # twice, so those get a compile-only check; grade them properly once a candidate exists.
            if v == 'compile_fail' and len(re.findall(r'^\s*module\b', it['verilog'], re.M)) > 1:
                v = compiles(it['verilog'])
        elif k == 'rtllm_tb':
            name = it['id'].split('/', 1)[1]
            v = 'mismatch' if name in RTLLM_BAD_REFS else score_rtllm(it['verilog'], it['_rtllm'][0], it['test'], it['_rtllm'][1])
        elif k == 'compile':
            v = compiles(it['verilog'])
        else:
            v = 'no_reference'
    except subprocess.TimeoutExpired:
        v = 'timeout'
    return v


def main():
    items = load_sources()
    print(f'loaded {len(items)} items', file=sys.stderr)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        for it, v in zip(items, pool.map(check, items, chunksize=16)):
            it['check'] = v
            it.pop('_rtllm', None)
    print('checks done', file=sys.stderr)

    ve = []
    for path in ['verilogeval_v2.jsonl', 'verilogeval_v2_reworded_v2.jsonl']:
        for l in open(f'{EX}/{path}'):
            r = json.loads(l)
            q = r['question']
            for b in VE_BOILER:
                q = re.sub(b, ' ', q, flags=re.S)
            w = words(q)
            ve.append((r['task_id'], w, collections.Counter(w), code_tokens(r['ref_sv'])))
    ve_ports = {}
    for l in open(f'{EX}/verilogeval_v2.jsonl'):
        r = json.loads(l)
        ve_ports[r['task_id']] = port_names(r['ref_sv'])
    used_by = collections.Counter(p for ps in ve_ports.values() for p in ps)
    ve_ports = {t: {p for p in ps if used_by[p] <= PORT_MAX_VE_PROBLEMS and len(p) > 2
                    and not PORT_GENERIC.fullmatch(p)} for t, ps in ve_ports.items()}

    def decon(it):
        w = words(it['spec']); cw = collections.Counter(w)
        ct = code_tokens(it['verilog']) if it['verilog'] else set()
        best_s = best_c = (0.0, None)
        for tid, vw, vc, vt in ve:
            s = rouge_l(w, vw, cw, vc)
            if s > best_s[0]:
                best_s = (s, tid)
            if ct:
                j = len(ct & vt) / len(ct | vt)
                if j > best_c[0]:
                    best_c = (j, tid)
        ip = port_names(it['verilog']) if it['verilog'] else set()
        best_p = max(((len(ip & vp), t) for t, vp in ve_ports.items()), default=(0, None))
        return best_s, best_c, best_p

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        sims = list(pool.map(decon, items, chunksize=64))

    kept, dropped, seen = [], [], set()
    for it, (bs, bc, bp) in zip(items, sims):
        it.update(ve_spec_rouge_l=round(bs[0], 3), ve_spec_nearest=bs[1],
                  ve_code_jaccard=round(bc[0], 3), ve_code_nearest=bc[1],
                  ve_ports_shared=bp[0], ve_ports_nearest=bp[1] if bp[0] else None)
        reasons = []
        if bs[0] > SPEC_ROUGE:
            reasons.append('spec_close_to_verilogeval')
        if bc[0] > CODE_JACCARD:
            reasons.append('code_close_to_verilogeval')
        if bp[0] >= PORT_SHARED:
            reasons.append('ports_match_verilogeval')
        it['ve_manual_match'] = manual_leak(it)
        if it['ve_manual_match']:
            reasons.append('manual_verilogeval_match')
        if it['check'] not in ('pass', 'compiles', 'no_reference'):
            reasons.append(f'reference_{it["check"]}')
        key = ' '.join(words(it['spec']))
        if key in seen:
            reasons.append('duplicate_spec')
        seen.add(key)
        (dropped if reasons else kept).append(dict(it, drop_reasons=reasons) if reasons else it)

    # Tier = how far the reference is trusted. Retrieval prefers 'verified'; 'compiles' entries are
    # upgraded to 'verified' later when an agent's independent design matches the reference (plan, M3).
    for it in kept:
        it['tier'] = {'pass': 'verified', 'compiles': 'compiles'}.get(it['check'], 'no_reference')
    with open(f'{OUT}/memory_dataset.jsonl', 'w') as f:
        for it in kept:
            f.write(json.dumps(it) + '\n')
    with open(f'{OUT}/dropped.jsonl', 'w') as f:
        for it in dropped:
            f.write(json.dumps(it) + '\n')

    lines = [f'thresholds: spec ROUGE-L > {SPEC_ROUGE} or code Jaccard > {CODE_JACCARD} or >= {PORT_SHARED} distinctive port names against VerilogEval v2 (156 problems, original + reworded specs)',
             f'{"source":22s} {"loaded":>7s} {"kept":>7s}  drop reasons']
    by = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for it in kept:
        by[it['source']][0] += 1; by[it['source']][1] += 1
    for it in dropped:
        by[it['source']][0] += 1
        by[it['source']][2].update(it['drop_reasons'])
    for s, (n, k, c) in by.items():
        lines.append(f'{s:22s} {n:7d} {k:7d}  {dict(c)}')
    lines.append(f'{"total":22s} {len(items):7d} {len(kept):7d}')
    lines.append('tiers in kept: ' + str(dict(collections.Counter(i['tier'] for i in kept))))
    lines.append('check kinds in kept: ' + str(dict(collections.Counter((i['source'], i['check']) for i in kept))))
    close = sorted(dropped, key=lambda i: -max(i['ve_spec_rouge_l'], i['ve_code_jaccard']))
    lines.append('closest dropped items (id -> VerilogEval problem):')
    for i in close[:15]:
        lines.append(f'  {i["id"]} -> spec {i["ve_spec_rouge_l"]} {i["ve_spec_nearest"]} | code {i["ve_code_jaccard"]} {i["ve_code_nearest"]}')
    near = sorted(kept, key=lambda i: -max(i['ve_spec_rouge_l'], i['ve_code_jaccard']))
    lines.append('closest KEPT items (just under the thresholds; check these by eye):')
    for i in near[:15]:
        lines.append(f'  {i["id"]} -> spec {i["ve_spec_rouge_l"]} {i["ve_spec_nearest"]} | code {i["ve_code_jaccard"]} {i["ve_code_nearest"]}')
    pm = collections.Counter(i['ve_ports_nearest'] for i in dropped if 'ports_match_verilogeval' in i['drop_reasons'])
    lines.append('dropped by port names, per VerilogEval problem: ' + str(dict(pm.most_common())))
    mm = collections.Counter(i['ve_manual_match'] for i in dropped if 'manual_verilogeval_match' in i['drop_reasons'])
    lines.append(f'dropped by hand review (manual_leaks.txt), per VerilogEval problem: {dict(mm.most_common())}')
    open(f'{OUT}/report.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    assert lcs(list('abcbdab'), list('bdcaba')) == 4  # self-check of the LCS used for ROUGE-L
    assert port_names('module m(input clk, output reg [1:0] walk_left, aaah);') == {'clk', 'walk_left', 'aaah'}
    main()
