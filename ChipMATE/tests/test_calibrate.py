"""Run with `python3 tests/test_calibrate.py` (or pytest). Needs iverilog. The rehearsal (about a minute) runs every
stage against tests/fake_vllm.py; it needs the openai package and data/memory_src/verified_dataset.jsonl, else it is skipped."""
import json, os, random, signal, subprocess, sys, tempfile, time
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..'), os.path.join(HERE, '..', 'paper_repro')]
import calibrate
from chipmate import backends

SCRIPT = os.path.join(HERE, '..', 'paper_repro', 'calibrate.py')
DATA = os.path.join(HERE, '..', '..', 'data', 'memory_src', 'verified_dataset.jsonl')


def answer(text, lps, **stats):
    a = backends.Answer(text)
    a.stats, a.logprobs = stats, lps
    return a


def test_answer_stats():
    text = 'é ```verilog\nab\n```'  # é is two bytes, here split over two tokens
    lps = [(b'\xc3', -9.0), (b'\xa9 ', -1.0), (b'```verilog\n', -1.0), (b'a', -2.0), (b'b\n', -4.0), (b'```', -1.0), (b'<end>', 0.0)]
    s = backends.answer_stats(answer(text, lps, tokens=7), 'ab')
    assert s == {'tokens': 7, 'lp_mean': round(-18 / 7, 4), 'lp_min': -9.0, 'lp_code': -3.0}
    assert backends.answer_stats(answer(text, lps[1:], tokens=6), 'ab')['lp_code'] is None  # tokens don't spell the text
    assert backends.answer_stats(answer(text, lps, tokens=7), 'We can not extract')['lp_code'] is None
    assert backends.answer_stats(answer(text, [], tokens=7), 'ab') == {'tokens': 7}
    assert backends.answer_stats('plain', 'ab') is None


def test_request_carries_only_what_was_set():
    sent = []

    def create(**k):
        sent.append(k)
        return NS(usage=NS(completion_tokens=1), choices=[NS(finish_reason='stop', message=NS(content='x'), logprobs=None)])
    b = object.__new__(backends.OpenAICompatBackend)
    b.model, b.timeout, b.max_retries, b._is_reasoner = 'm', 1, 1, False
    b._client = NS(chat=NS(completions=NS(create=create)))
    old = backends.TOP_K, backends.LOGPROBS
    try:
        backends.TOP_K, backends.LOGPROBS = None, False
        assert b.generate('p') == ['x']
        backends.TOP_K, backends.LOGPROBS = '-1', True
        b.generate('p')
    finally:
        backends.TOP_K, backends.LOGPROBS = old
    assert set(sent[0]) == {'model', 'messages', 'timeout', 'temperature', 'top_p', 'max_tokens'}  # as before top_k existed
    assert sent[1]['extra_body'] == {'top_k': -1} and sent[1]['logprobs'] is True


def test_problems():
    p = json.load(open(calibrate.PROBLEMS))
    ids = [i for r in p['rounds'].values() for i in r]
    assert {r: len(v) for r, v in p['rounds'].items()} == calibrate.SIZES
    assert len(ids) == len(set(ids)) == len(p['kind'])


def test_decisions():
    rng = random.Random(0)
    base = {i: float(rng.random() < .6) for i in range(300)}
    better = {i: float(v or rng.random() < .4) for i, v in base.items()}
    worse = {i: float(v and rng.random() < .8) for i, v in base.items()}
    cur = calibrate.CURRENT
    d = calibrate.decide('round1', {cur: base, 'a': better, 'b': worse})
    assert d['go'] and d['setting'] == 'a'
    assert calibrate.decide('round2', {cur: base, 'a': better})['go']
    for rnd in ('round1', 'round2'):  # equal or worse settings never replace the current one
        for new in (dict(base), worse):
            d = calibrate.decide(rnd, {cur: base, 'a': new})
            assert not d['go'] and d['setting'] == cur
    noise = {**base, **{i: 1 - base[i] for i in range(20)}}  # a small lead or loss inside the noise
    d = calibrate.decide('round2', {cur: base, 'a': noise})
    assert not d['go'] and d['setting'] == cur


def test_budget_sizes_round2():
    assert calibrate.affordable(4.0, 84.24)[1] == 925         # Rs 0.094 per run: everything fits
    cost, n = calibrate.affordable(6.0, 84.24)                # Rs 0.14 per run
    assert 600 < n < 925 and 60 + cost * (1500 + 1560 + 2 * n) <= 700
    assert calibrate.affordable(60.0, 84.24)[1] == 0


def test_rehearsal():
    try:
        import openai  # noqa: F401
    except ImportError:
        return print('skip rehearsal: no openai package')
    if not os.path.exists(DATA):
        return print('skip rehearsal: no verified_dataset.jsonl')
    import fake_vllm
    vev2 = [json.loads(l) for l in open(calibrate.VEV2)][5:155:50]
    refs = {**fake_vllm.verithoughts(), **{p['question']: p['ref_sv'].replace('RefModule', 'TopModule') for p in vev2}}
    srv = fake_vllm.serve(0, refs, {(0.8, 20): 1.0, (1.0, -1): 0.03}, delay=0.05)
    url = f'http://127.0.0.1:{srv.server_address[1]}/v1'
    with tempfile.TemporaryDirectory() as td:
        full = json.load(open(calibrate.PROBLEMS))
        small = {'rounds': {r: full['rounds'][r][:n] for r, n in (('timing', 4), ('round1', 12), ('round2', 16))}, 'kind': full['kind']}
        json.dump(small, open(f'{td}/problems.json', 'w'))
        with open(f'{td}/vev2.jsonl', 'w') as f:
            f.writelines(json.dumps(p) + '\n' for p in vev2)
        out = f'{td}/calib'
        env = {**os.environ, 'CALIB_DIR': out, 'CALIB_PROBLEMS': f'{td}/problems.json', 'CALIB_VEV2': f'{td}/vev2.jsonl', 'CALIB_EVERY': '1', 'PARALLEL': '12',
               'NUM_VERIFY_TESTS': '40', 'V_URL': url, 'P_URL': url, 'CHIPMATE_MEMORY': 'stray export, must not reach a run'}
        cmd = lambda *a: [sys.executable, SCRIPT, *a]

        def go(*a, code=0):
            r = subprocess.run(cmd(*a), env=env, capture_output=True, text=True)
            assert r.returncode == code, (a, r.stdout[-3000:], r.stderr[-3000:])
            return r.stdout + r.stderr

        assert 'run `calibrate.py report round1` first' in go('run', 'round2', code=1)
        go('run', 'timing', '--price', '84.24')
        assert 'tokens/s per answer' in go('report', 'timing')
        assert set(srv.seen) == {(1.0, -1, 0.95, True), (1.0, -1, 0.95, False)}

        # Stop round 1 part-way, look at it, then continue.
        srv.delay = 1.5  # slow enough that it can't finish before the stop
        p = subprocess.Popen(cmd('run', 'round1'), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = lambda n: calibrate.read_jsonl(f'{out}/round1/{n}/samples.jsonl')
        end = time.time() + 60
        while not rows(calibrate.CURRENT) and time.time() < end:
            time.sleep(0.1)
        live = go('status')
        assert 'RUNNING: t1.0_koff' in live and 'cache 42% full' in live, live
        p.send_signal(signal.SIGINT)
        p.wait(30)
        srv.delay = 0.05
        before = sum(len(rows(n)) for n in calibrate.SETTINGS)
        assert 0 < before < 72, before
        assert 'NOT RUNNING' in go('status')
        assert 'is not finished' in go('report', 'round1', code=1)
        with open(f'{out}/round1/{calibrate.CURRENT}/samples.jsonl', 'a') as f:
            f.write('{"id": "half a li')  # what a kill in the middle of a write leaves
        go('run', 'round1')
        for n in calibrate.SETTINGS:
            assert sorted(r['id'] for r in rows(n)) == sorted(small['rounds']['round1']), n  # all there, none twice
        assert {k[:2] for k in srv.seen} == set(calibrate.SETTINGS.values())
        assert 'it goes to round 2' in go('report', 'round1')
        assert json.load(open(f'{out}/round1/decision.json'))['setting'] == 't0.8_k20'

        go('run', 'round2')
        assert 'switch to it' in go('report', 'round2')
        go('run', 'final')
        assert 't0.8_k20 100.0, run 18' in go('report', 'final')
        stats = [s for r in rows('t0.8_k20') for t in r['turn_logs'] for s in t['v_stats']]
        assert stats and all(s['lp_mean'] == s['lp_code'] == -0.5 and s['tokens'] for s in stats)
        hist = calibrate.read_jsonl(f'{out}/progress.jsonl')
        assert len(hist) > 5 and all(h['time'] and h['arms'] for h in hist)
        assert '30/30 runs done (100%)' in open(f'{out}/status.txt').read()
    srv.shutdown()


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
