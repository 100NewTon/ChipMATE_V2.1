"""Build the frozen pattern library for the memory runs, and pick its match threshold without touching VerilogEval.

Library: data/memory_src/verified_dataset.jsonl (testbench- or second-design-verified items), minus RTLLM v2 and
ChipBench (kept out as possible second benchmarks), minus the dev hold-out (memory.is_dev).
Threshold: the median top-1 BM25 score of the dev hold-out specs, so about half of in-distribution specs get a card.
The share of VerilogEval specs over it is printed for information only (spec text, no answers or results).

Usage: python3 memory_src/build_library.py   -> writes data/memory_src/library.jsonl(.gz), prints the threshold
"""
import collections, gzip, json, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
from chipmate import memory

DATA = os.path.join(HERE, '..', '..', '..', 'data', 'memory_src')
OUT = os.path.join(DATA, 'library.jsonl')
DROP = ('rtllm_v2', 'chipbench_gen', 'chipbench_refmodel', 'pyhdl_eval')
KEEP = ('id', 'source', 'spec', 'verilog', 'tier', 'evidence')


def main():
    n = collections.Counter()
    with open(OUT, 'w') as out:
        for line in open(os.path.join(DATA, 'verified_dataset.jsonl')):
            it = json.loads(line)
            if it['source'] in DROP or it['tier'] != 'verified' or not it.get('verilog'):
                n['dropped ' + it['source']] += 1
                continue
            out.write(json.dumps({k: it[k] for k in KEEP if k in it}) + '\n')
            n['kept ' + it['source']] += 1
    with open(OUT, 'rb') as f, open(OUT + '.gz', 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as g:
        g.write(f.read())
    print(dict(sorted(n.items())))

    lib = memory.Library(OUT, tiers=('verified',))
    dev = [json.loads(l) for l in open(os.path.join(DATA, 'dev.jsonl'))]
    dev_top = [lib.top(it['spec'])[1] for it in dev]
    thr = statistics.median(dev_top)
    print(f'library entries (dev held out): {len(lib.items)}; dev specs: {len(dev)}')
    print(f'dev top-1 score quartiles: {[round(q, 1) for q in statistics.quantiles(dev_top, n=4)]}')
    print(f'THRESHOLD (dev median): {thr:.1f}')
    ve = [json.loads(l)['question'] for l in open(os.path.join(HERE, '..', '..', 'examples', 'verilogeval_v2_reworded_v2.jsonl'))]
    shown = sum(lib.top(q)[1] >= thr for q in ve)
    print(f'VerilogEval specs that would get a card: {shown}/{len(ve)} (information only)')


if __name__ == '__main__':
    main()
