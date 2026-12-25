"""queue_changed_loop.sh from start to end on 2 problems, with a fake model server: no GPU, about a minute.

Run: python3 tests/rehearse_changed_loop.py PYTHON_WITH_OPENAI [OUT_DIR]
Checks the decision rule, sample counts, order, request settings, resume after a half-written line, the money limit, the
manifest, and that changed_loop_stats.py reads the result.
"""
import json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.join(HERE, '..', 'paper_repro')
sys.path[:0] = [HERE, PR]
import fake_vllm
from changed_loop_stats import gain_verdict

assert [gain_verdict(c).split()[0] for c in ((8, 2, 14), (3.5, 1, 6), (8, -1, 17), (-8, -14, -2), (-3, -5, -1))] == ['HOLDS:', 'NOT', 'NOT', 'REVERSED:', 'NOT']

PY, OUT, N = sys.argv[1], os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp()), 2
os.makedirs(f'{OUT}/bin', exist_ok=True)
refs = {p['question']: p['ref_sv'] for p in map(json.loads, open(f'{PR}/runs/final_evidence/changed.jsonl'))}
if not shutil.which('timeout'):  # macOS
    with open(f'{OUT}/bin/timeout', 'w') as f:
        f.write(f'#!{sys.executable}\nimport subprocess, sys\ntry: sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)\n'
                'except subprocess.TimeoutExpired: sys.exit(124)\n')
    os.chmod(f.name, 0o755)


def queue(run, srv, spent=0, **env):
    e = {**os.environ, 'PATH': f'{OUT}/bin:{os.environ["PATH"]}', 'PY': PY, 'OUT': f'{OUT}/{run}', 'REHEARSE': str(N), 'PARALLEL': '8',
         'V_URL': (url := f'http://127.0.0.1:{srv.server_address[1]}/v1'), 'P_URL': url, 'CHIPMATE_VOTE': '1',  # the queue must drop this switch
         'RENTED_AT': str(int(time.time() - spent / 84.24 * 3600)), **env}
    p = subprocess.run(['bash', f'{PR}/queue_changed_loop.sh'], env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def rows(run):
    return [json.loads(l) for l in open(f'{OUT}/{run}/samples.jsonl')]


def full():
    srv = fake_vllm.serve(0, refs, {(1.0, None): 0.5}, delay=0.02)
    out = queue('loop', srv)
    r = rows('loop')
    assert out.count(f'{10 * N} of {10 * N} samples') == 2 and len({(x['task_id'], x['seed']) for x in r}) == len(r) == 20 * N, out
    assert all('__twin' in x['task_id'] for x in r[:10 * N]) and all('__orig' in x['task_id'] for x in r[10 * N:])  # changed first
    assert set(srv.seen) == {(1.0, None, 0.95, False)} and srv.cards == 0, srv.seen
    assert {len(x['turn_logs']) for x in r} <= {1, 2, 3} and {tl['n'] for x in r for tl in x['turn_logs']} == {3}
    assert max(len(x['turn_logs']) for x in r) == 3 and 'vote=False' in open(f'{OUT}/loop/log.txt').read()
    assert {'pass', 'mismatch'} <= {x['verdict'] for x in r}
    subprocess.run(['shasum', '-a', '256', '-c', '--quiet', 'MANIFEST.sha256'], cwd=f'{OUT}/loop', check=True)
    # A run killed while saving: the half line is dropped and only that sample is made again.
    p, asked = f'{OUT}/loop/samples.jsonl', sum(srv.seen.values())
    text = open(p).read()
    with open(p, 'w') as f:
        f.write(text[:-200])
    queue('loop', srv)
    assert len(rows('loop')) == 20 * N and sum(srv.seen.values()) - asked <= 18
    s = subprocess.run([sys.executable, f'{PR}/changed_loop_stats.py', f'{OUT}/loop'], capture_output=True, text=True)
    assert s.returncode == 0 and 'our setup - loop (main)' in s.stdout and '== the loop, both versions' in s.stdout, s.stdout + s.stderr[-3000:]
    return 'full run, resume and analysis ok\n' + s.stdout


def money():
    srv = fake_vllm.serve(0, refs, {}, delay=5)
    assert f'0 of {10 * N} samples' in queue('late', srv, spent=141) and not srv.seen  # nothing starts above the limit
    t = time.time()
    out = queue('cut', srv, PRICE='14400', BUDGET='80')  # Rs 80 last 20 seconds
    assert time.time() - t < 45 and out.count(f' of {10 * N} samples') == 2 and len(rows('cut')) < 20 * N, out
    return 'money limit ok'


with ThreadPoolExecutor() as pool:
    for f in [pool.submit(full), pool.submit(money)]:
        print(f.result(), flush=True)
print('REHEARSAL OK')
