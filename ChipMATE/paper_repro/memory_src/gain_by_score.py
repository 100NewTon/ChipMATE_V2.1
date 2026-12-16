"""Pass@1 gain of a library arm over the baseline, binned by retrieval score (quartiles).

If the low-score bins lose points, raise CHIPMATE_LIB_MIN_SCORE (on the dev slice, not here).
Usage: python3 gain_by_score.py BASE/samples.jsonl ARM/samples.jsonl memory_dataset.jsonl [tiers=verified,compiles]
"""
import collections, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from chipmate.memory import Library  # noqa: E402

SPECS = os.path.join(HERE, '..', '..', '..', 'data', 'verilog-eval', 'dataset_spec-to-rtl')


def pass1(path):
    c = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        c[r['task_id']].append(r['verdict'] == 'pass')
    return {t: sum(v) / len(v) for t, v in c.items()}


def main(base, arm, lib_path, tiers='verified,compiles'):
    b, a = pass1(base), pass1(arm)
    lib = Library(lib_path, tiers=tuple(tiers.split(',')))
    rows = []
    for t in sorted(set(a) & set(b)):
        # shortcut: scores the original spec; rerun on the reworded specs if those were the arm's input
        spec = open(glob.glob(os.path.join(SPECS, t + '_prompt.txt'))[0]).read()
        rows.append((lib.top(spec)[1], a[t] - b[t]))
    rows.sort()
    q = len(rows) // 4
    for i in range(4):
        part = rows[i * q:(i + 1) * q] if i < 3 else rows[3 * q:]
        print(f'Q{i + 1} score {part[0][0]:6.1f}-{part[-1][0]:6.1f}  n={len(part):3d}  '
              f'gain {100 * sum(g for _, g in part) / len(part):+5.1f} pts')


if __name__ == '__main__':
    main(*sys.argv[1:])
