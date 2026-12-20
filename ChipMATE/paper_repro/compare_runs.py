"""Compare VerilogEval v2 runs: pass rates by problem category, paired bootstraps, and (for runs that save every
candidate) generation vs selection: how often any candidate passes, and how often the pick finds it.

Usage: python3 compare_runs.py            (runs in RUNS that exist under runs/; candidate grades cached in runs/_grades.json)
"""
import collections, json, os, random, re, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE, os.path.join(HERE, 'memory_src')]
from official_tb import score_vev2
import fsm_set

T = os.path.join(HERE, '..', '..', 'data', 'verilog-eval', 'dataset_spec-to-rtl')
CACHE = os.path.join(HERE, 'runs', '_grades.json')
# (dir, label, harness): 'old' = before the 2026-12-19 cross_verify fixes (a587140), so only 'new' runs are paired.
RUNS = [('4b_vonly', 'V only, 1 cand', 'old'), ('4b_n3t1', 'n3 t1', 'old'), ('4b_paper', 'run 1: paper n3 t3', 'old'),
        ('4b_paper_origspec', 'paper, original specs', 'old'), ('4b_n6t1_vote', 'run 10: n6 t1 vote', 'old'),
        ('4b_n6t1_vote_repair', 'run 11: n6 t1 vote+repair', 'old'), ('4b_paper_vote', 'run 12: n3 t3 vote', 'old'),
        ('4b_b0', 'B0: paper n3 t3', 'new'), ('4b_n6t1_vote_lintpick', 'run 15: n6 t1 vote+lint pick', 'new'),
        ('4b_paper_lint', 'run 16: paper + lint feedback', 'new'), ('4b_v6e', 'run 18: n6 vote + 2nd round', 'new'),
        ('4b_full', 'run 17: 18 + library + repairs', 'new')]
PAIRS = [('4b_b0', '4b_n6t1_vote_lintpick'), ('4b_b0', '4b_paper_lint'), ('4b_paper', '4b_b0'),
         ('4b_paper', '4b_n6t1_vote'), ('4b_n6t1_vote', '4b_n6t1_vote_lintpick'),
         ('4b_n6t1_vote_lintpick', '4b_v6e'), ('4b_b0', '4b_v6e'), ('4b_v6e', '4b_full'), ('4b_b0', '4b_full')]
# Runs with a fresh second round (CHIPMATE_RETRY_FRESH) and runs with library cards (CHIPMATE_MEMORY=library_verified).
FRESH, MEMORY = {'4b_v6e', '4b_full'}, {'4b_full'}
LIB = os.path.join(HERE, '..', '..', 'data', 'memory_src', 'library.jsonl')


def card_codes():
    """task_id -> the card's Verilog exactly as run 17 shows it (same call as inference.py), only for covered problems."""
    from chipmate.memory import Library
    lib = Library(LIB, tiers=('verified',))
    out = {}
    for l in open(os.path.join(HERE, '..', 'examples', 'verilogeval_v2_reworded_v2.jsonl')):  # the specs the runs see
        p = json.loads(l)
        b = lib.block(p['question'], 63.6, 1500)
        if b:
            out[p['task_id']] = b.split('```verilog\n', 1)[1].rsplit('\n```', 1)[0]
    return out


def categories():
    cat = {}
    for l in open(fsm_set.VE):
        p = json.loads(l)
        cat[p['task_id']] = ('FSM' if fsm_set.is_fsm(p['question'], p['ref_sv'])
                             else 'seq' if re.search(r'posedge|negedge', p['ref_sv']) else 'comb')
    return cat


def grade(args):
    t, code = args
    return score_vev2(code, open(f'{T}/{t}_test.sv').read(), open(f'{T}/{t}_ref.sv').read())


def per_problem(rows, ok=lambda r: r['verdict'] == 'pass'):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['task_id']].append(ok(r))
    return {t: sum(v) / len(v) for t, v in by.items()}, by


def pass_at_k(by, k):
    from math import comb
    return 100 * sum(1 - comb(len(v) - sum(v), k) / comb(len(v), k) for v in by.values()) / len(by)


def boot(a, b, ids, n=10000):
    d = [b[t] - a[t] for t in ids]
    if not d: return 0.0, 0.0, 0.0  # empty category (only in partial runs)
    rng = random.Random(0)
    s = sorted(sum(rng.choice(d) for _ in d) / len(d) * 100 for _ in range(n))
    return sum(d) / len(d) * 100, s[n // 40], s[n - n // 40]


def main():
    cat = categories()
    print('problem categories:', dict(collections.Counter(cat.values())))
    data = {d: [json.loads(l) for l in open(os.path.join(HERE, 'runs', d, 'samples.jsonl'))]
            for d, _, _ in RUNS if os.path.exists(os.path.join(HERE, 'runs', d, 'samples.jsonl'))}

    print(f'\n{"run":34} {"harness":7} {"pass@1":>6} {"pass@5":>6} {"pass@10":>7} {"comb":>5} {"seq":>5} {"FSM":>5}'
          f' {"cfail%":>6} {"agree":>5} {"agree ok%":>9} {"turns":>5}')
    for d, label, h in RUNS:
        if d not in data:
            continue
        rows = data[d]
        p, by = per_problem(rows)
        bycat = {c: 100 * sum(p[t] for t in p if cat[t] == c) / max(1, sum(cat[t] == c for t in p)) for c in ('comb', 'seq', 'FSM')}
        agree = [r for r in rows if r.get('matched')]
        print(f'{label:34} {h:7} {100 * sum(p.values()) / len(p):6.1f} {pass_at_k(by, 5):6.1f} {pass_at_k(by, 10):7.1f}'
              f' {bycat["comb"]:5.1f} {bycat["seq"]:5.1f} {bycat["FSM"]:5.1f}'
              f' {100 * sum(r["verdict"] == "compile_fail" for r in rows) / len(rows):6.1f}'
              f' {100 * len(agree) / len(rows):5.1f} {100 * sum(r["verdict"] == "pass" for r in agree) / max(1, len(agree)):9.1f}'
              f' {sum(r["turns_used"] for r in rows) / len(rows):5.2f}')

    cards = {}
    print('\npaired by problem (b minus a, pass@1 points, 95% bootstrap CI over the 156 problems):')
    for a, b in PAIRS:
        if a in data and b in data:
            pa, _ = per_problem(data[a]); pb, _ = per_problem(data[b])
            ids = sorted(set(pa) & set(pb))
            m, lo, hi = boot(pa, pb, ids)
            cats = {c: boot(pa, pb, [t for t in ids if cat[t] == c])[0] for c in ('comb', 'seq', 'FSM')}
            same = 'same harness' if dict((d, h) for d, _, h in RUNS)[a] == dict((d, h) for d, _, h in RUNS)[b] else 'harness differs'
            print(f'  {a} -> {b}: {m:+.1f} ({lo:+.1f} .. {hi:+.1f})  comb {cats["comb"]:+.1f} seq {cats["seq"]:+.1f}'
                  f' FSM {cats["FSM"]:+.1f}  [{same}]')
            if (a in MEMORY) != (b in MEMORY):  # cards only reach covered problems: the rest is a within-run control
                cards = cards or card_codes()
                for name, sub in (('card shown', [t for t in ids if t in cards]), ('no card', [t for t in ids if t not in cards])):
                    m, lo, hi = boot(pa, pb, sub)
                    print(f'      {name:10} ({len(sub):3} problems): {m:+.1f} ({lo:+.1f} .. {hi:+.1f})')

    # Generation vs selection, for runs that saved every candidate.
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = {(r['task_id'], c) for d in data for r in data[d] for tl in r['turn_logs'] for c in tl.get('v_codes', [])
            if f'{r["task_id"]}\0{c}' not in cache}
    if todo:
        print(f'\ngrading {len(todo)} new candidates ...', flush=True)
        todo = sorted(todo)
        with ProcessPoolExecutor() as pool:
            for (t, c), v in zip(todo, pool.map(grade, todo, chunksize=16)):
                cache[f'{t}\0{c}'] = v
        json.dump(cache, open(CACHE, 'w'))
    for d, label, _ in RUNS:
        if d not in data or 'v_codes' not in data[d][0]['turn_logs'][0]:
            continue
        rows = data[d]
        ok = lambda r, c: cache[f'{r["task_id"]}\0{c}'] == 'pass'
        t0 = [ok(r, c) for r in rows for c in r['turn_logs'][0]['v_codes']]
        anyc = per_problem(rows, lambda r: any(ok(r, c) for tl in r['turn_logs'] for c in tl['v_codes']))[0]
        any0 = per_problem(rows, lambda r: any(ok(r, c) for c in r['turn_logs'][0]['v_codes']))[0]
        picked = per_problem(rows)[0]
        print(f'\n{label}: first-turn candidate pass rate {100 * sum(t0) / len(t0):.1f}%;'
              f' a passing candidate exists in the sample: first turn {100 * sum(any0.values()) / len(any0):.1f},'
              f' any turn {100 * sum(anyc.values()) / len(anyc):.1f}; picked {100 * sum(picked.values()) / len(picked):.1f}')
        for c in ('comb', 'seq', 'FSM'):
            ids = [t for t in picked if cat[t] == c]
            if not ids:
                continue
            cand = [ok(r, x) for r in rows if cat[r['task_id']] == c for x in r['turn_logs'][0]['v_codes']]
            print(f'  {c:4}: candidate {100 * sum(cand) / len(cand):5.1f}  exists {100 * sum(anyc[t] for t in ids) / len(ids):5.1f}'
                  f'  picked {100 * sum(picked[t] for t in ids) / len(ids):5.1f}')
        um = [r for r in rows if not r.get('matched')]
        print(f'  not agreed: {len(um)}/{len(rows)} samples, picked pass {100 * sum(r["verdict"] == "pass" for r in um) / max(1, len(um)):.1f}%,'
              f' a passing candidate exists in {100 * sum(any(ok(r, c) for tl in r["turn_logs"] for c in tl["v_codes"]) for r in um) / max(1, len(um)):.1f}%')
        if d in FRESH:
            r2 = [r for r in rows if len(r['turn_logs']) > 1]
            c1 = [ok(r, c) for r in r2 for c in r['turn_logs'][0]['v_codes']]
            c2 = [ok(r, c) for r in r2 for c in r['turn_logs'][1]['v_codes']]
            e1 = sum(any(ok(r, c) for c in r['turn_logs'][0]['v_codes']) for r in r2)
            e2 = sum(any(ok(r, c) for tl in r['turn_logs'] for c in tl['v_codes']) for r in r2)
            from2 = [r for r in r2 if r['verilog'] in r['turn_logs'][1]['v_codes'] and r['verilog'] not in r['turn_logs'][0]['v_codes']]
            print(f'  second round: {len(r2)}/{len(rows)} samples ({100 * len(r2) / len(rows):.1f}%), agreed after it'
                  f' {sum(r["matched"] for r in r2)}; candidate pass round 1 {100 * sum(c1) / max(1, len(c1)):.1f}%'
                  f' round 2 {100 * sum(c2) / max(1, len(c2)):.1f}%; a passing candidate exists: round 1 {e1}, pooled {e2};'
                  f' picked pass {sum(r["verdict"] == "pass" for r in r2)}; pick from round 2: {len(from2)}'
                  f' ({sum(r["verdict"] == "pass" for r in from2)} pass)')
        if d in MEMORY:
            import difflib
            cards = cards or card_codes()
            sim = lambda a, b: difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            cr = [r for r in rows if r['task_id'] in cards]
            near = [r for r in cr if sim(r['verilog'], cards[r['task_id']]) > 0.8]
            print(f'  card shown: {len(cr)} samples, picked pass {100 * sum(r["verdict"] == "pass" for r in cr) / max(1, len(cr)):.1f}%;'
                  f' pick >80% similar to its card {len(near)} ({sum(r["verdict"] == "pass" for r in near)} pass)')


if __name__ == '__main__':
    main()
