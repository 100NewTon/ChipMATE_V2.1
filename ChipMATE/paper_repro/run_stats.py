"""Summarise one run folder (samples.jsonl, plus stderr.log if present).

Usage: python3 run_stats.py <run_dir> [--elapsed SECONDS --parallel N --price PER_HOUR]
With --elapsed/--parallel (as smoke_test.sh passes them) it also estimates the full queues.
"""
import argparse, collections, json, math, os

# Cost of each queue_4b.sh run relative to one paper-settings VerilogEval run (156 problems x 10
# samples, n=3, t=3). Rough: assumes cost grows with samples x candidates x turns actually used.
# Core-only plan: runs 3, 5, 7, 8, 9 are commented out in queue_4b.sh. Weights if restored: rtllm 50/156,
# nobacktrack 1, n5t3 5/3, n3t5 1.3, repo 0.85.
# Runs 1, 2, 4, 6, 10-16 and B0 are done (commented out in queue_4b.sh); these are the runs still to do.
# 17-18: 6 candidates plus a second round of 6 for ~44% of samples (run 15 took ~0.95x a paper run).
QUEUE_4B = {'17 full': 1.4, '18 v6e (control)': 1.35}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--elapsed', type=float)
    ap.add_argument('--parallel', type=int)
    ap.add_argument('--price', type=float, default=0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.run_dir, 'samples.jsonl'))]
    log = os.path.join(a.run_dir, 'stderr.log')
    log = open(log).read() if os.path.exists(log) else ''

    n = len(rows)
    if not n:
        print('no samples saved'); return
    verdicts = collections.Counter(r['verdict'] for r in rows)
    synth = collections.Counter(r.get('verdict_synth') for r in rows)
    matched = [r for r in rows if r.get('matched')]
    wrong_agree = [r for r in matched if r['verdict'] != 'pass']
    responses = sum(r['turns_used'] * r['turn_logs'][0]['n'] * 2 for r in rows if r.get('turn_logs'))
    truncated = log.count('response truncated at max_tokens')
    failed = log.count('generation failed')

    print(f'\n== {a.run_dir}')
    print(f'samples saved: {n} over {len({r["task_id"] for r in rows})} problems; generation failures in log: {failed}')
    print(f'official verdicts: {dict(verdicts)}')
    print(f'random-testbench verdicts: {dict(synth)}')
    print(f'agents agreed (matched): {len(matched)}/{n}; of those, wrong by the official testbench: {len(wrong_agree)}')
    print(f'average turns used: {sum(r["turns_used"] for r in rows) / n:.2f}')
    print(f'model responses cut off at max_tokens: {truncated}/{responses}'
          + (f' ({100 * truncated / responses:.1f}%)' if responses else ''))

    if any('v_repaired' in t for r in rows for t in r.get('turn_logs', [])):
        rep = sum(t.get('v_repaired', 0) for r in rows for t in r['turn_logs'])
        print(f'compile repairs that returned code: {rep}; final answers that do not compile: {verdicts.get("compile_fail", 0)}/{n}')

    problems = []
    if failed:
        problems.append('some generations failed: check logs/vllm_*.log, then re-run (finished samples are kept)')
    if responses and truncated / responses > 0.05:
        problems.append('more than 5% of responses hit the token cap: set CHIPMATE_MAX_TOKENS=8192 and re-run the smoke test')
    if verdicts.get('no_code', 0) > 0.1 * n:
        problems.append('more than 10% of samples have no extractable code: look at a few "verilog" fields in samples.jsonl')
    print('CHECK: ' + ('looks fine' if not problems else '\n  - ' + '\n  - '.join(problems)))

    if a.elapsed and a.parallel:
        per_job_batch = a.elapsed / math.ceil(n / a.parallel)  # seconds per batch of `parallel` jobs
        one_run_h = math.ceil(156 * 10 / a.parallel) * per_job_batch / 3600
        total_h = one_run_h * sum(QUEUE_4B.values())
        print(f'\nestimate (rough; from {n} jobs in {a.elapsed / 60:.1f} min at PARALLEL={a.parallel}):')
        print(f'  one paper-settings VerilogEval run: {one_run_h:.1f} h')
        print(f'  whole queue_4b.sh ({len(QUEUE_4B)} runs): {total_h:.1f} h' + (f'  ~ {total_h * a.price:.0f} at {a.price}/h' if a.price else ''))
        for name, w in QUEUE_4B.items():
            print(f'    run {name}: {one_run_h * w:.1f} h')


if __name__ == '__main__':
    main()
