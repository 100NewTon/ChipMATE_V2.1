"""Run the 4B pair on the verified memory FSMs and grade every answer against the item's own evidence.

The question it answers: are the memory FSMs as hard as VerilogEval's? If the pair passes them far more often than
VerilogEval's FSMs, they are too easy to help as memory and harder problems are needed.
Graders, by the evidence that put the item in the verified set (build_verified_set.py):
  own_tb        VeriCoder: the item's own testbench
  rtllm_tb      RTLLM v2: the benchmark testbench
  benchmark_ref ChipBench: its VerilogEval-style testbench against the reference
  equiv_second  VeriThoughts / ChipBench Ref Model Gen: matches the reference on the cross-verify stimulus
Generation settings, servers and models come from the same environment variables as vev2/vev2_framework.py;
N_SAMPLES defaults to 2 here. LIMIT=k runs only the first k items (smoke test).
Usage: OUT_DIR=runs/4b_fsm_check N_INNER=6 MAX_TURNS=1 CHIPMATE_VOTE=1 python3 memory_src/fsm_check.py
       python3 memory_src/fsm_check.py --refs   (Mac, no GPU: grade every reference with its own grader)
"""
import collections, json, os, re, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..'), os.path.join(HERE, '..', 'vev2'), os.path.join(HERE, '..', '..')]
os.environ.setdefault('N_SAMPLES', '2')
os.environ.setdefault('OUT_DIR', os.path.join(HERE, '..', 'runs', '4b_fsm_check'))
import fsm_set  # noqa: E402
from build_memory_dataset import RTLLM_BAD_REFS, run_tb  # noqa: E402
from build_verified_set import equivalent, top_module  # noqa: E402
from official_tb import rename_top, score_rtllm, score_vev2  # noqa: E402
import vev2_framework as vf  # noqa: E402  (gen_one, passk and the run settings)

RTLLM = os.path.join(HERE, '..', '..', 'examples', 'rtllm_v2.jsonl')


def load_items(keep=lambda it: fsm_set.is_fsm(it['spec'], it['verilog'])):
    """Verified items that `keep` accepts, with their top module, port list and size features."""
    rtllm = {r['task_id']: r for r in map(json.loads, open(RTLLM))}
    items = []
    for it in map(json.loads, open(fsm_set.VERIFIED)):
        if not keep(it):
            continue
        ref = it['verilog']
        mods = re.findall(r'\bmodule\s+(\w+)', ref)
        if it['evidence'] == 'own_tb':  # the module the testbench instantiates, as build_verified_set picks it
            top = next((m for m in mods if re.search(rf'\b{m}\s*(#\s*\(.*?\))?\s*\w+\s*\(', it['test'], re.S)), None)
        elif it['evidence'] == 'rtllm_tb':
            r = rtllm[it['id'].split('/', 1)[1]]
            top, it['_rtllm'] = r['module_name'], (r['module_name'], r.get('tb_files'))
        else:
            top = None
        it['top'] = top or top_module(ref)
        m = re.search(rf'\bmodule\s+{it["top"]}\b.*?\bendmodule\b', ref, re.S)
        it['ref_ports'] = m.group(0) if m else ref  # run_problem reads only the port list
        it['features'] = fsm_set.features(it['spec'], ref)
        items.append(it)
    return items


def as_top(code, top):
    """The candidate with its top module named `top`; left alone when it already defines `top`
    (renaming would clash in multi-module answers)."""
    return code if re.search(rf'\bmodule\s+{top}\b', code) else (rename_top(code, top) or code)


def grade(it, code):
    """'pass', 'mismatch', 'compile_fail', 'timeout' or 'no_code', from the item's own evidence."""
    if not code or 'module' not in code:
        return 'no_code'
    e = it['evidence']
    if e == 'own_tb':
        return run_tb(as_top(code, it['top']), it['test'])
    if e == 'rtllm_tb':
        name = it['id'].split('/', 1)[1]
        return 'mismatch' if name in RTLLM_BAD_REFS else score_rtllm(code, it['_rtllm'][0], it['test'], it['_rtllm'][1])
    if e == 'benchmark_ref':
        return score_vev2(code, it['test'], it['verilog'])
    try:
        return 'pass' if equivalent(it['verilog'], as_top(code, it['top']), it['spec']) else 'mismatch'
    except TypeError:  # same shortcut as build_verified_set: parameterised port widths parse_ports can't resolve
        return 'harness_error'


def summary(items, by_item, ref_ok):
    ok = [it for it in items if ref_ok[it['id']] and by_item.get(it['id'])]
    p1 = lambda its: (sum(vf.passk(sum(v == 'pass' for v in by_item[i['id']]), len(by_item[i['id']]), 1)
                          for i in its) / len(its) * 100) if its else float('nan')
    ve = [p for p in map(json.loads, open(fsm_set.VE)) if fsm_set.is_fsm(p['question'], p['ref_sv'])]
    if os.path.exists(os.path.join(fsm_set.RUN, 'samples.jsonl')):  # runs/ is not in git: absent on a fresh GPU box
        rates = fsm_set.pass_rates(fsm_set.RUN)
        ve_line = (f'pass@1 VerilogEval FSMs in {os.path.basename(fsm_set.RUN)} (same FSM rule, {len(ve)} problems): '
                   f'{statistics.mean(rates.get(p["task_id"], 0) for p in ve) * 100:.1f}')
    else:
        ve_line = f'VerilogEval comparison skipped: {fsm_set.RUN} not here (re-run this script on the Mac: it resumes and only summarises)'
    lines = [f'items with samples whose reference passes its own grader: {len(ok)} of {len(items)}',
             f'pass@1 memory FSMs, all: {p1(ok):.1f}',
             *(f'  {s:22s} {p1([i for i in ok if i["source"] == s]):5.1f}  over {sum(i["source"] == s for i in ok)}'
               for s in sorted({i['source'] for i in ok})),
             *(f'  states {lo}-{hi}: {p1(g):5.1f}  over {len(g)}' for lo, hi in ((0, 3), (4, 5), (6, 99))
               for g in [[i for i in ok if lo <= i['features']['states'] <= hi]]),
             ve_line,
             'decision rule (set before the run): memory pass@1 above 75 means the memory FSMs are too easy, gather harder ones;'
             ' near the VerilogEval number means they are hard enough',
             'verdicts: ' + str(dict(collections.Counter(v for i in ok for v in by_item[i['id']])))]
    return '\n'.join(lines)


def main(items=None, summarize=summary):
    """Generate for every item (resumable), grade the final answers, write samples.jsonl and summary.txt."""
    items = load_items() if items is None else items
    if os.environ.get('LIMIT'):
        items = items[:int(os.environ['LIMIT'])]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        ref_verdicts = dict(zip((i['id'] for i in items), pool.map(lambda i: grade(i, i['verilog']), items)))
    ref_ok = {k: v == 'pass' for k, v in ref_verdicts.items()}
    bad = [k for k, v in ref_ok.items() if not v]
    print(f'{len(items)} items; reference fails its own grader here: {len(bad)} {bad[:20]}', file=sys.stderr)
    if '--refs' in sys.argv:
        print(collections.Counter(ref_verdicts.values()))
        return

    os.makedirs(vf.OUT_DIR, exist_ok=True)
    out = os.path.join(vf.OUT_DIR, 'samples.jsonl')
    by_item = collections.defaultdict(list)
    if os.path.exists(out):
        for r in map(json.loads, open(out)):
            by_item[r['id']].append(r['verdict'])
    done = {(r['id'], r['seed']) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [(it, s) for it in items for s in range(vf.N_SAMPLES) if (it['id'], s) not in done]
    print(f'config: out={vf.OUT_DIR} n_samples={vf.N_SAMPLES} n_inner={vf.N_INNER} max_turns={vf.MAX_TURNS} '
          f'vote={bool(os.environ.get("CHIPMATE_VOTE"))}; {len(jobs)} jobs todo', file=sys.stderr)
    v = vf.OpenAICompatBackend(model=vf.V_MODEL, api_key='EMPTY', base_url=vf.V_URL)
    p = vf.OpenAICompatBackend(model=vf.P_MODEL, api_key='EMPTY', base_url=vf.P_URL)
    t0, n = time.time(), 0
    with open(out, 'a') as f, ThreadPoolExecutor(max_workers=vf.PARALLEL_PROBLEMS) as pool:
        futs = {pool.submit(vf.gen_one, it['id'], it['spec'], it['ref_ports'], v, p, s): (it, s) for it, s in jobs}
        for fut in as_completed(futs):
            it, s = futs[fut]
            res = fut.result()
            if res is None:  # not saved, so a re-run retries it
                continue
            rec = res.to_dict()
            verd = grade(it, rec['verilog'])
            by_item[it['id']].append(verd)
            f.write(json.dumps({'id': it['id'], 'seed': s, 'source': it['source'], 'evidence': it['evidence'],
                                'features': it['features'], 'verdict': verd, **rec}) + '\n')
            f.flush()
            n += 1
            if n % 10 == 0:
                sys.stderr.write(f'  [{n}/{len(jobs)}] {n / (time.time() - t0):.2f}/s last={it["id"]} v={verd}\n')
    text = summarize(items, by_item, ref_ok)
    open(os.path.join(vf.OUT_DIR, 'summary.txt'), 'w').write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
