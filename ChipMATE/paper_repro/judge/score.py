"""Score the answers. Usage: python3 score.py judge out/judge_31b.jsonl [run, default 4b_v6e] | python3 score.py solo out/solo_31b.jsonl

Rules fixed before any answer was seen. Each case has 4 answers (2 per A/B order).
  PRIMARY   majority: take the second design if more answers choose it than the first; otherwise keep run 18's pick.
  secondary strict: take the second design only if it leads by 2 or more.
Keeping every pick is right in 96 of the 136 cases, so a judge is useful only if fixed > broken.
"""
import collections, json, os, random, re, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
sys.path[:0] = [os.path.dirname(PR), PR]
from chipmate.prompts import extract_verilog
from compare_runs import boot, categories, grade, pass_at_k, per_problem

RUN18 = [json.loads(l) for l in open(f'{PR}/runs/4b_v6e/samples.jsonl')]


def parse(text):
    """0 for A, 1 for B, 2 for neither, None when there is no answer line."""
    m = re.findall(r'ANSWER:\s*\**\s*(A|B|NEITHER)\b', text or '', re.I)
    return {'A': 0, 'B': 1, 'NEITHER': 2}[m[-1].upper()] if m else None


def vote_rows(run):
    """Each sample with the verdict of the plain vote's pick. For run 18 that is the run's own answer; run 15 broke ties by
    lint and B0 did not vote, so their own answers are not the judge's starting point."""
    from cases import PR, ranked, saved_votes
    G, rows = json.load(open(f'{PR}/runs/_grades.json')), []
    for s in saved_votes(run):
        g, _, o = ranked(s)
        rows.append({'task_id': s['task_id'], 'verdict': G[f'{s["task_id"]}\0{s["v"][g[o[0]][0]]}'] if o else s['verdict']})
    return rows


def judge(path, run='4b_v6e'):
    from cases import files
    key, cat, RUN = json.load(open(files(run)[1])), categories(), vote_rows(run)
    votes, c, letters = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    for r in map(json.loads, open(path)):
        cid, swap = r['id'].rsplit('|', 1)
        ans = parse(r['text'])
        c['answers'] += 1; c['cut'] += r['finish'] == 'length'; c['no answer line'] += ans is None
        letters['ABN'[ans] if ans is not None else '-'] += 1
        design = ans ^ int(swap) if ans in (0, 1) else 'none'
        votes[cid][design] += 1
        c['right'] += design == key[cid]['right']; c['wrong'] += design == 1 - key[cid]['right']
    print(f'{path}\n{dict(c)}; letters {dict(letters)} (A and B should be about equal)')
    print(f'single answers that pick a design: {100 * c["right"] / max(1, c["right"] + c["wrong"]):.1f}% right')
    if len(votes) < len(key):
        print(f'PARTIAL: {len(votes)} of {len(key)} cases have answers; the rest keep the vote\'s pick')
    base, _ = per_problem(RUN)
    ids, n = sorted(base), collections.Counter(r['task_id'] for r in RUN)
    for name, lead in (('PRIMARY majority', 1), ('secondary strict', 2)):
        hit, delta, tab = collections.defaultdict(list), collections.Counter(), collections.Counter()
        for cid, v in votes.items():
            t, switch, right = cid.split('|')[0], v[1] - v[0] >= lead, key[cid]['right']
            hit[t].append(switch == right)
            tab['fixed' if switch and right else 'broken' if switch else 'missed' if right else 'kept'] += 1
            delta[t] += (1 if right else -1) if switch else 0
        rng, ts = random.Random(0), sorted(hit)  # resample problems: cases of one problem are not independent
        acc = []
        for _ in range(10000):
            x = [h for t in rng.choices(ts, k=len(ts)) for h in hit[t]]
            acc.append(sum(x) / len(x))
        acc.sort()
        new = {t: base[t] + delta[t] / n[t] for t in ids}
        m, lo, hi = boot(base, new, ids)
        flat = [h for x in hit.values() for h in x]
        print(f'{name}: right in {sum(flat)}/{len(flat)} cases = {100 * sum(flat) / len(flat):.1f}% ({100 * acc[250]:.1f} .. {100 * acc[9749]:.1f}); {dict(tab)}')
        print(f'  pass@1 {100 * sum(base.values()) / len(ids):.2f} -> {100 * sum(new.values()) / len(ids):.2f}  {m:+.2f} ({lo:+.2f} .. {hi:+.2f})  '
              + ' '.join(f'{k} {boot(base, new, [t for t in ids if cat[t] == k])[0]:+.1f}' for k in ('comb', 'seq', 'FSM')))


def solo(path):
    rows = [json.loads(l) for l in open(path)]
    codes = [extract_verilog(r['text']) for r in rows]
    with ProcessPoolExecutor() as pool:
        verdicts = list(pool.map(grade, [(r['id'], c) for r, c in zip(rows, codes)], chunksize=4))
    for r, v, c in zip(rows, verdicts, codes):
        r.update(task_id=r['id'], verdict=v, verilog=c)
    with open(path.replace('.jsonl', '_graded.jsonl'), 'w') as f:
        f.writelines(json.dumps({k: r[k] for k in ('task_id', 'k', 'verdict', 'verilog', 'tokens', 'finish')}) + '\n' for r in rows)
    p, by = per_problem(rows)
    base, by18 = per_problem(RUN18)
    ids, cat, k = sorted(p), categories(), min(map(len, by.values()))
    print(f'{path}: {len(rows)} answers, {len(ids)}/156 problems, {k} to {max(map(len, by.values()))} per problem; '
          f'{dict(collections.Counter(verdicts))}; cut {sum(r["finish"] == "length" for r in rows)}')
    print(f'pass@1 {100 * sum(p.values()) / len(ids):.1f}' + (f', pass@5 {pass_at_k(by, 5):.1f}' if k >= 5 else '')
          + f'   run 18 on the same problems: {100 * sum(base[t] for t in ids) / len(ids):.1f}, pass@5 {pass_at_k({t: by18[t] for t in ids}, 5):.1f}')
    m, lo, hi = boot(base, p, ids)
    print(f'31B alone minus run 18: {m:+.1f} ({lo:+.1f} .. {hi:+.1f})  '
          + ' '.join(f'{c} {boot(base, p, [t for t in ids if cat[t] == c])[0]:+.1f}' for c in ('comb', 'seq', 'FSM')))
    none = [t for t in ids if not any(r['verdict'] == 'pass' for r in RUN18 if r['task_id'] == t)]
    print(f'problems run 18 never solves: {len(none)}; the 31B solves {sum(p[t] > 0 for t in none)} of them at least once')


if __name__ == '__main__':
    {'judge': judge, 'solo': solo}[sys.argv[1]](*sys.argv[2:])
