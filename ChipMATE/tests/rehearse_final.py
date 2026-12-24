"""queue_final.sh from start to end on 2 problems per stage, with a fake model server: no GPU, a few minutes.

Run: python3 tests/rehearse_final.py PYTHON_WITH_OPENAI [OUT_DIR]
Checks sample counts, request settings, who gets a memory card, resume after a half-written line, both budget stops, the
manifest, and that final_stats.py reads the result.
"""
import glob, json, os, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.join(HERE, '..', 'paper_repro')
sys.path[:0] = [HERE, PR, os.path.join(PR, 'judge')]
import fake_vllm, twins

PY, OUT = sys.argv[1], os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp())
RUNS, N = f'{OUT}/runs', 2
os.makedirs(f'{OUT}/bin', exist_ok=True)
read = lambda p: [json.loads(l) for l in open(p)]
ex = os.path.join(PR, '..', 'examples')
with open(f'{OUT}/orig.jsonl', 'w') as f:
    f.writelines(open(f'{ex}/verilogeval_v2.jsonl').readlines()[60:60 + N])
twins.pipeline(f'{ex}/verilogeval_v2_reworded_v2.jsonl', OUT, N)
refs = {p['question']: p['ref_sv'] for f in (f'{ex}/verilogeval_v2.jsonl', f'{ex}/verilogeval_v2_reworded_v2.jsonl', f'{ex}/rtllm_v2.jsonl',
                                             f'{OUT}/changed.jsonl') for p in read(f)}
if not shutil.which('timeout'):  # macOS
    with open(f'{OUT}/bin/timeout', 'w') as f:
        f.write(f'#!{sys.executable}\nimport subprocess, sys\ntry: sys.exit(subprocess.run(sys.argv[2:], timeout=float(sys.argv[1])).returncode)\n'
                'except subprocess.TimeoutExpired: sys.exit(124)\n')
    os.chmod(f.name, 0o755)
srv = fake_vllm.serve(0, refs, {(1.0, None): 0.5}, delay=0.02)
URL = f'http://127.0.0.1:{srv.server_address[1]}/v1'


def queue(runs=RUNS, spent=0, **env):
    e = {**os.environ, 'PATH': f'{OUT}/bin:{os.environ["PATH"]}', 'PY': PY, 'RUNS': runs, 'REHEARSE': str(N), 'OG': f'{OUT}/orig.jsonl',
         'V_URL': URL, 'P_URL': URL, 'RENTED_AT': str(int(time.time() - spent / 84.24 * 3600)), **env}
    t = time.time()
    p = subprocess.run(['bash', f'{PR}/queue_final.sh'], env=e, capture_output=True, text=True)
    print(f'queue: {time.time() - t:.0f} s, exit {p.returncode}', flush=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


rows = lambda d: read(f'{RUNS}/{d}/samples.jsonl')
WANT = {'final_orig_loop': 10 * N, 'final_orig_best': 10 * N, 'final_changed': 20 * N, 'final_mem_none': 5 * N, 'final_mem_real': 5 * N,
        'final_mem_placebo': 5 * N, 'final_rtllm_loop': 10 * N, 'final_rtllm_best': 10 * N}
counts = lambda: {d: len({(r['task_id'], r['seed']) for r in rows(d)}) for d in WANT}

out = queue()
assert 'SKIPPED' not in out and 'INCOMPLETE' not in out and counts() == WANT, (out[-2000:], counts())
assert set(srv.seen) == {(1.0, None, 0.95, False)}, srv.seen
assert srv.cards == 2 * 5 * N * 12, srv.cards  # both card arms: 6 pairs, one round, both agents
turns = lambda d: {len(r['turn_logs']) for r in rows(d)}
assert max(turns('final_orig_loop')) == max(turns('final_rtllm_loop')) == 5 and max(turns('final_orig_best')) == 2 and turns('final_mem_real') == {1}
assert {r['verdict'] for r in rows('final_changed')} & {'pass'} and {r['verdict'] for r in rows('final_rtllm_best')} & {'pass'}
subprocess.run(['shasum', '-a', '256', '-c', '--quiet', 'final_evidence/MANIFEST.sha256'], cwd=RUNS, check=True)
print('full run ok:', counts(), flush=True)

# A run killed while saving: the half line is dropped and only that sample is made again.
p, asked = f'{RUNS}/final_rtllm_best/samples.jsonl', sum(srv.seen.values())
text = open(p).read()
with open(p, 'w') as f:
    f.write(text[:-200])
queue()
assert counts() == WANT and all(len(rows(d)) == WANT[d] for d in WANT) and sum(srv.seen.values()) - asked <= 24
print('resume ok', flush=True)

# Money: Rs 700 spent leaves room for the 75-rupee memory stage only if 700 + 75 + 25 <= 780, so nothing starts.
out = queue(runs=f'{OUT}/runs_late', spent=700)
assert out.count('SKIPPED for budget') == 6 and not glob.glob(f'{OUT}/runs_late/final_*/samples.jsonl'), out
# A stage that overruns is cut off when the budget is used up, and the later ones do not start.
srv.delay = 10
t = time.time()
out = queue(runs=f'{OUT}/runs_cut', spent=0, PRICE='30000', BUDGET='780')  # Rs 780 last 94 seconds
print(f'budget cut after {time.time() - t:.0f} s:', [l for l in out.splitlines() if 'SKIPPED' in l or 'INCOMPLETE' in l][:3])
assert time.time() - t < 130 and 'INCOMPLETE' in out and 'SKIPPED' in out, out
print('budget stops ok', flush=True)

r = subprocess.run([sys.executable, f'{PR}/final_stats.py', RUNS], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert all(f'== {x}.' in r.stdout for x in 'ABCDEF') and r.stdout.count('VERDICT') == 2, r.stdout
print(r.stdout + '\nREHEARSAL OK')
