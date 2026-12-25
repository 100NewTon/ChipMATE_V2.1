"""The published loop against our setup on the 32 changed problems. Rules: plans/changed-loop-2026-12-25.md, fixed before the run.

Usage: python3 changed_loop_stats.py [LOOP_DIR] | tee ../../paper/analysis/changed_loop_stats.txt     (Mac, no GPU)
Checks every saved verdict against a second grading on this machine. Reproduces the published numbers of our setup (final_stats.py, part E) before it looks at the loop.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor

import final_stats as fs

RUNS = os.path.join(fs.HERE, 'runs')
SESSION = 3.7  # points by which one setup has differed between two sessions; our setup and the loop ran on different days


def gain_verdict(ci):
    """Our setup minus the loop. A difference that two sessions of one setup can produce is not claimed."""
    if abs(ci[0]) > SESSION and fs.sign(ci):
        return 'HOLDS: the gain also holds when a published rule changes' if ci[0] > 0 else 'REVERSED: the loop did better on the changed problems'
    return 'NOT SHOWN on the changed problems'


def main(loop_dir):
    probs = {p['task_id']: p for p in map(json.loads, open(os.path.join(RUNS, 'final_evidence', 'changed.jsonl')))}
    ours, loop = fs.load(RUNS, 'final_changed'), fs.load(*os.path.split(loop_dir))
    path = os.path.join(RUNS, '_changed_loop_picks.json')  # what our vote picks after its first 6 pairs: fixed data, slow to replay
    picks = json.load(open(path)) if os.path.exists(path) else {}
    path_grades = os.path.join(RUNS, '_grades_final.json')  # written by final_stats.py; only read here
    grades = json.load(open(path_grades)) if os.path.exists(path_grades) else {}
    with ProcessPoolExecutor() as pool:
        r2 = [k for k, r in ours.items() if k[0].endswith('twin') and len(r['turn_logs']) > 1]
        todo = [k for k in r2 if f'{k[0]} {k[1]}' not in picks]
        picks |= {f'{t} {s}': c for (t, s), c in zip(todo, pool.map(fs.revote, [(ours[k], probs[k[0]]) for k in todo], chunksize=4))}
        vote = {**ours, **{k: {**ours[k], 'verilog': picks[f'{k[0]} {k[1]}'], 'turn_logs': ours[k]['turn_logs'][:1]} for k in r2}}
        codes = sorted({(k[0], r['verilog']) for a in (ours, loop, vote) for k, r in a.items() if r['verilog']})
        new = [c for c in codes if '\0'.join(c) not in grades]
        grades |= {'\0'.join(c): v for c, v in zip(new, pool.map(fs.grade, new, chunksize=8))}
    if todo:
        json.dump(picks, open(path, 'w'))
    ok = {c for c in codes if grades['\0'.join(c)] == 'pass'}
    for a in (ours, loop):
        off = [k for k, r in a.items() if ((k[0], r['verilog']) in ok) != (r['verdict'] == 'pass')]
        assert not off, f'the regrade differs from the saved verdict: {off[:5]}'

    def rate(arm, kind, keys):
        """problem -> pass@1 over the samples in `keys`"""
        rows = [{'task_id': t.partition('__')[0], 'x': (t, arm[t, s]['verilog']) in ok} for t, s in keys if t.endswith(kind)]
        return fs.cr.per_problem(rows, lambda r: r['x'])[0]

    def line(name, arm, p, kind, keys):
        rows = [arm[k] for k in keys if k[0].endswith(kind)]
        st = [s for r in rows for tl in r['turn_logs'] for s in tl['v_stats'] + tl['p_stats'] if s and s['tokens']]
        print(f'{name:34} pass@1 {100 * sum(p.values()) / len(p):.1f}; {len(rows)} samples, {len(p)} problems; pairs per sample '
              f'{sum(tl["n"] for r in rows for tl in r["turn_logs"]) / len(rows):.2f}; tokens per sample {sum(s["tokens"] for s in st) / len(rows):.0f}; '
              f'answers cut at the limit {100 * sum(s["cut"] for s in st) / max(1, len(st)):.2f}%')

    diff = lambda a, b: fs.cr.boot(a, b, sorted(a))
    a, b = rate(ours, 'orig', ours), rate(ours, 'twin', ours)
    print('== our setup, 24 December (known)')
    line('our setup, unchanged', ours, a, 'orig', ours)
    line('our setup, changed', ours, b, 'twin', ours)
    print('changed - unchanged', fs.show(diff(a, b)))
    known = [round(100 * sum(p.values()) / 32, 2) for p in (a, b)] + [round(x, 1) for x in diff(a, b)[1:]]
    assert known == [57.19, 30.94, -40.6, -12.8], known
    if not loop:
        return print('\nno loop samples yet')

    both = sorted(set(ours) & set(loop))
    L, O, V = rate(loop, 'twin', both), rate(ours, 'twin', both), rate(vote, 'twin', both)
    print('\n== the 32 changed problems; our setup and the loop ran on different days')
    for name, arm, p in (('published loop', loop, L), ('our setup', ours, O), ('vote over our first 6 pairs', vote, V)):
        line(name, arm, p, 'twin', both)
    for name, p in (('our setup - loop (main)', O), ('6-pair vote - loop (closest budget)', V)):
        print(f'{name:36} {fs.show(diff(L, p)):24} {gain_verdict(diff(L, p))}')

    orig = rate(loop, 'orig', loop)
    if orig:
        twin = {t: x for t, x in rate(loop, 'twin', loop).items() if t in orig}
        orig = {t: orig[t] for t in twin}
        print('\n== the loop, both versions, same run')
        line('published loop, unchanged', loop, orig, 'orig', loop)
        ci = diff(orig, twin)
        print(f'changed - unchanged {fs.show(ci)}', 'RECALL: the loop also loses points' if fs.sign(ci) < 0 else 'no loss was shown for the loop')


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(RUNS, 'changed_loop'))
