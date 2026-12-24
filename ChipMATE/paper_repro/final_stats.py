"""The analysis of the final paper runs (queue_final.sh), written before they ran. Rules: plans/final-runs-2026-12-24.md.

Usage: python3 final_stats.py [RUNS_DIR] | tee ../../paper/analysis/final_stats.txt     (Mac, no GPU, a few minutes)
Grades every saved candidate with the official testbenches (cached in RUNS_DIR/_grades_final.json), then prints
  A completeness   B original specs   C memory placebo   D near-copies of the reference   E changed specs   F RTLLM
"""
import difflib, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE, os.path.join(HERE, 'memory_src'), os.path.join(HERE, 'judge')]
import compare_runs as cr
import twins
from chipmate.cross_verify import behaviour_vote, spec_codes
from official_tb import score_rtllm

SPECS = os.path.join(HERE, '..', 'examples', 'verilogeval_v2.jsonl')
RTLLM = {p['task_id']: p for p in map(json.loads, open(os.path.join(HERE, '..', 'examples', 'rtllm_v2.jsonl')))}
REPORTED = {'pass@1': 75.0, 'V alone': 67.4}  # ChipMATE Table 1, 4B
NOISE = 3.0  # points; the paper treats smaller differences between sessions as undetected
ORIG, MEMO = ('final_orig_loop', 'final_orig_best'), ('final_mem_none', 'final_mem_real', 'final_mem_placebo')
RT, CHANGED = ('final_rtllm_loop', 'final_rtllm_best'), 'final_changed'


def against_reported(p, se, reported):
    """One run against a published number that has no interval: both the sampling interval and the noise floor must clear it."""
    if abs(p - reported) >= NOISE and abs(p - reported) > 1.96 * se:
        return 'ABOVE the reported value' if p > reported else 'BELOW the reported value'
    return 'NOT DISTINGUISHABLE from the reported value'


def sign(ci):
    return -1 if ci[2] < 0 else 1 if ci[1] > 0 else 0


def memory_verdict(real_none, plac_none, real_plac):
    """Each argument is (difference, low, high)."""
    if sign(real_none) >= 0:
        return 'NOT REPLICATED: the harm of real cards does not repeat; weaken the memory claim to run 17 only'
    any_card, match = sign(plac_none) < 0, sign(real_plac) < 0
    if any_card and match:
        return 'BOTH: an unrelated card hurts, and a similar-looking card hurts more'
    if any_card:
        return 'ANY CARD: an unrelated card also hurts; the harm cannot be put down to misleading matches'
    if match:
        return 'MATCH: only similar-looking cards are shown to hurt; extra code alone is not shown to'
    return 'INCONCLUSIVE: the harm repeats, but these runs cannot say why'


def changed_verdict(ci):
    """changed - unchanged, on the same 32 problems."""
    if sign(ci) < 0:
        return 'RECALL: the pair loses points when a published rule changes; part of its score on these problems is recall'
    if sign(ci) > 0:
        return 'NO DROP: the pair does better on the changed specs'
    return 'NOT SHOWN: no drop shown; one smaller than about 15 points can be missed'


def grade(a):
    """Official verdict of one candidate, whichever benchmark the task is from. For a changed problem (X__twin):
    'pass' the new design, 'old' the published design, else the failure."""
    t, code = a
    if t in RTLLM:
        p = RTLLM[t]
        return score_rtllm(code, p['module_name'], p['testbench'], p.get('tb_files'))
    t, _, kind = t.partition('__')
    if kind == 'twin':
        published, new = twins.grade((t, code))
        return 'old' if published == 'pass' else new
    return cr.grade((t, code))


def first_turns(r, n):
    """The loop's sample had it been allowed only n turns: its turns do not depend on how many may follow."""
    logs, carry = r['turn_logs'][:n], ''
    for tl in logs:
        c = tl['v_codes'][tl['best_pair']]
        carry = carry if c.startswith('We can not') else c
    return {**r, 'turn_logs': logs, 'verilog': logs[-1]['best_v_so_far'] or carry}


def load(runs, d):
    p = os.path.join(runs, d, 'samples.jsonl')
    return {(r['task_id'], r['seed']): r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def common(arms):
    """Only the samples that every compared arm has, so a run stopped early still gives a fair comparison."""
    keys = sorted(set.intersection(*(set(a) for a in arms)))
    return [[a[k] for k in keys] for a in arms]


def show(ci):
    return f'{ci[0]:+.1f} [{ci[1]:+.1f}, {ci[2]:+.1f}]'


def tokens(code):
    return re.findall(r'\w+|[^\w\s]', re.sub(r'//[^\n]*|/\*.*?\*/', '', code, flags=re.S))


def near_copies(rows, refs):
    """Of the passing answers on problems whose reference has 10+ code lines: the share at least 90% token-identical to it."""
    big = {t for t, ref in refs.items() if sum(bool(l.split('//')[0].strip()) for l in ref.splitlines()) >= 10}
    ok = [r for r in rows if r['verdict'] == 'pass' and r['task_id'] in big]
    ref = {t: [w for w in tokens(refs[t]) if w != 'RefModule'] for t in big}
    hit = sum(difflib.SequenceMatcher(None, ref[r['task_id']], [w for w in tokens(r['verilog']) if w != 'TopModule'],
                                      autojunk=False).ratio() >= 0.9 for r in ok)
    return f'{hit}/{len(ok)} = {100 * hit / max(1, len(ok)):.0f}% over {len(big)} problems'


def revote(args):
    """The pick had the sample stopped after round 1: same candidates, same stimuli."""
    r, p = args
    t0 = r['turn_logs'][0]
    v = [c for c in t0['v_codes'] if not c.startswith('We can not')]
    q = [c for c in t0['p_codes'] if not c.startswith('We can not')]
    pick = behaviour_vote(p['ref_sv'], v, q, num_tests=1000, seed=r['seed'], codes=spec_codes(p['question'])) if v else None
    return v[pick[0]] if pick else t0['best_v_so_far']


def main(runs):
    prob = {p['task_id']: p for p in map(json.loads, open(SPECS))}
    cat = cr.categories()
    data = {d: load(runs, d) for d in (*ORIG, CHANGED, *MEMO, *RT)}

    print('== A. completeness')
    for d, rows in data.items():
        per = {}
        for t, _ in rows:
            per[t] = per.get(t, 0) + 1
        print(f'{d:18} {len(rows):5} samples, {len(per)} problems, {min(per.values(), default=0)}-{max(per.values(), default=0)} per problem')

    path = os.path.join(runs, '_grades_final.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted({(r['task_id'], c) for rows in data.values() for r in rows.values() for tl in r['turn_logs']
                   for c in tl['v_codes']} - {tuple(k.split('\0', 1)) for k in cache})
    with ProcessPoolExecutor() as pool:
        for (t, c), v in zip(todo, pool.map(grade, todo, chunksize=16)):
            cache[f'{t}\0{c}'] = v
    json.dump(cache, open(path, 'w'))
    verdict = lambda r, c: cache[f'{r["task_id"]}\0{c}'] if c else 'no_code'  # '' = no candidate simulated
    ok = lambda r, c: verdict(r, c) == 'pass'
    first = lambda r: sum(ok(r, c) for c in r['turn_logs'][0]['v_codes']) / len(r['turn_logs'][0]['v_codes'])
    mean = lambda p: 100 * sum(p.values()) / len(p)

    def diff(a, b):
        return cr.boot(a, b, sorted(a))

    def versus(loop5, best, probs, where, reported=None):
        """The published loop (3 turns), the same loop allowed 5 turns, and our best setup."""
        P = {}
        for name, rows in (('loop, 3 turns', [first_turns(r, 3) for r in loop5]), ('loop, 5 turns', loop5), ('best setup', best)):
            P[name], by = cr.per_problem(rows, lambda r: ok(r, r['verilog']))
            n = len(rows) / len(by)
            se = 100 * sum(x * (1 - x) / max(1, n - 1) for x in P[name].values()) ** .5 / len(by)
            v1, _ = cr.per_problem(rows, first)
            st = [s for r in rows for tl in r['turn_logs'] for s in tl.get('v_stats', []) + tl.get('p_stats', []) if s and s['tokens']]
            print(f'{name}: pass@1 {mean(P[name]):.1f} (sampling interval +-{1.96 * se:.1f}), pass@5 {cr.pass_at_k(by, min(5, int(n))):.1f}'
                  + ''.join(f', {c} {100 * sum(v for t, v in P[name].items() if cat[t] == c) / max(1, sum(cat[t] == c for t in P[name])):.1f}'
                            for c in ('comb', 'seq', 'FSM') if reported))
            if reported:
                print(f'      {against_reported(mean(P[name]), se, reported["pass@1"])} ({reported["pass@1"]})')
            print(f'      one Verilog candidate alone {mean(v1):.1f}{" (reported %s)" % reported["V alone"] if reported else ""}; pairs per sample '
                  f'{sum(tl["n"] for r in rows for tl in r["turn_logs"]) / len(rows):.2f}; tokens per sample '
                  f'{sum(s["tokens"] for s in st) / len(rows):.0f}; answers cut at the limit {100 * sum(s["cut"] for s in st) / max(1, len(st)):.2f}%')
        r2 = [r for r in best if len(r['turn_logs']) > 1]
        with ProcessPoolExecutor() as pool:
            pick = {(r['task_id'], r['seed']): c for r, c in zip(r2, pool.map(revote, [(r, probs[r['task_id']]) for r in r2], chunksize=8))}
        P['round 1'], _ = cr.per_problem(best, lambda r: ok(r, pick.get((r['task_id'], r['seed']), r['verilog'])))
        for label, a, b in (('best setup - 3-turn loop (main; more generation)', 'loop, 3 turns', 'best setup'),
                            ('best setup - 5-turn loop (closest budget)', 'loop, 5 turns', 'best setup'),
                            ('6-pair vote - 3-turn loop (same budget)', 'loop, 3 turns', 'round 1'),
                            ('second round, same candidates', 'round 1', 'best setup'),
                            ('5 turns - 3 turns, same samples', 'loop, 3 turns', 'loop, 5 turns')):
            ci = diff(P[a], P[b])
            print(f'{label:50} {show(ci):24} {"HOLDS" if sign(ci) > 0 else "REVERSED" if sign(ci) < 0 else "NOT SHOWN"} {where}')

    if all(data[d] for d in ORIG):
        loop, best = common([data[d] for d in ORIG])
        print(f'\n== B. original VerilogEval v2 specs, same session, {len(loop)} samples per arm')
        versus(loop, best, prob, 'on the original specs', REPORTED)

    if all(data[d] for d in MEMO):
        none, real, plac = common([data[d] for d in MEMO])
        print(f'\n== C. memory placebo: one round, card problems only, same session, {len(none)} samples per arm')
        final = [cr.per_problem(a)[0] for a in (none, real, plac)]
        cand = [cr.per_problem(a, first)[0] for a in (none, real, plac)]
        for what, (n, r, p) in (('pass@1 after the vote (primary)', final), ('share of candidates that pass', cand)):
            print(f'{what}: no card {mean(n):.1f}, real card {mean(r):.1f}, unrelated card {mean(p):.1f}')
            cis = diff(n, r), diff(n, p), diff(p, r)
            print(f'   real - none {show(cis[0])}   unrelated - none {show(cis[1])}   real - unrelated {show(cis[2])}')
            if n is final[0]:
                verdict_c = memory_verdict(*cis)
        print('VERDICT', verdict_c)

    print('\n== D. passing answers that nearly copy the reference (10+ line references, 90%+ of tokens in order)')
    refs = {t: p['ref_sv'] for t, p in prob.items()}
    for d, base in ((ORIG[0], runs), (ORIG[1], runs), ('4b_paper_origspec', os.path.join(HERE, 'runs')), ('4b_paper', os.path.join(HERE, 'runs')),
                    ('4b_b0', os.path.join(HERE, 'runs')), ('4b_v6e', os.path.join(HERE, 'runs'))):
        rows = load(base, d)
        if rows:
            rows = [first_turns(r, 3) for r in rows.values()] if d == ORIG[0] else rows.values()
            print(f'{d:18} {near_copies([{**r, "verdict": verdict(r, r["verilog"])} for r in rows] if d in ORIG else rows, refs)}')

    kinds = [{(t.partition('__')[0], s): r for (t, s), r in data[CHANGED].items() if t.endswith(k)} for k in ('__orig', '__twin')]
    if all(kinds):
        orig, twin = common(kinds)
        base = lambda r: r['task_id'].partition('__')[0]
        rate = lambda rows, f: cr.per_problem([{**r, 'task_id': base(r), 'x': f(r)} for r in rows], lambda r: r['x'])[0]
        print(f'\n== E. changed specs: our best setup, {len(orig)} samples of each kind, {len({base(r) for r in orig})} problems')
        for what, f in (('pass@1 (primary)', lambda r: ok(r, r['verilog'])), ('share of candidates that pass', first)):
            a, b = rate(orig, f), rate(twin, f)
            print(f'{what}: unchanged {mean(a):.1f}, changed {mean(b):.1f}, difference {show(diff(a, b))}')
            if what.startswith('pass@1'):
                verdict_e = changed_verdict(diff(a, b))
        old = [r for r in twin if verdict(r, r['verilog']) == 'old']
        fail = [r for r in twin if not ok(r, r['verilog'])]
        codes = [(r, c) for r in twin for c in r['turn_logs'][0]['v_codes']]
        print(f'changed specs answered with the old published design: {len(old)} of {len(twin)} answers ({len(old)} of {len(fail)} failures, '
              f'{len({r["task_id"] for r in old})} problems); {100 * sum(verdict(*x) == "old" for x in codes) / len(codes):.1f}% of first-round candidates')
        print('VERDICT', verdict_e)

    if all(data[d] for d in RT):
        loop, best = common([data[d] for d in RT])
        print(f'\n== F. RTLLM v2, {len({r["task_id"] for r in loop})} usable problems, same session, {len(loop)} samples per arm')
        versus(loop, best, RTLLM, 'on RTLLM')


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, 'runs'))
