"""Find the temperature and top_k that give the best final (voted) answers, on held-out VeriThoughts problems.

Setup = run 18: 6 V + 6 P, vote, a fresh second round when no pair agrees. top_p stays 0.95. Six settings race:
  timing  60 runs: 30 spare problems with log-probability logging on, then off. Fixes round 2's size from real cost.
  round1  all 6 settings on the same 250 problems. The best new one goes on; if none beats the current one, stop.
  round2  that one against the current setting on up to 925 new problems. Switch only if the paired 95% interval of
          the gap is above 0. Round 2 is judged on its own data.
  final   only after a switch: VerilogEval v2, 156 x 10, compared with run 18. Nothing is tuned on it.
The settings of a round run side by side, each in its own process, through memory_src/fsm_check.py (grading, resume).

On the GPU box (servers up, see gpu/start_servers.sh; use tmux):
  python3 calibrate.py run timing --price 84.24 && python3 calibrate.py report timing
  python3 calibrate.py run round1               && python3 calibrate.py report round1      (and so on)
  A run that stops is continued by the same command; finished samples are kept.
At any moment, from any shell:
  python3 calibrate.py status          what is running, progress, ETA, scores so far, servers, GPU, cost
  runs/calib/status.txt                the same page, rewritten every minute
  runs/calib/progress.jsonl            every past page as data, one line a minute
  runs/calib/<round>/<setting>/        samples.jsonl (every candidate), events.jsonl (every job start and end),
                                       log.txt, config.json
Problems were picked once with `calibrate.py pick` (Mac, about a minute) and are fixed in calibration_problems.json.
"""
import argparse, collections, fcntl, json, os, random, re, signal, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, 'memory_src'), os.path.join(HERE, 'vev2'), os.path.join(HERE, '..')]
RUNS = os.environ.get('CALIB_DIR', os.path.join(HERE, 'runs', 'calib'))
PROBLEMS = os.environ.get('CALIB_PROBLEMS', os.path.join(HERE, 'calibration_problems.json'))
SETTINGS = {f't{t}_k{k if k > 0 else "off"}': (t, k) for t in (1.0, 0.8, 0.6) for k in (-1, 20)}
CURRENT = 't1.0_koff'
SIZES = {'timing': 30, 'round1': 250, 'round2': 925}
ROUNDS = [*SIZES, 'final']
MIN_ROUND2 = 600          # below this round 2 can only see gaps above about 4 points: ask before going on
BUDGET, SETUP = 700, 60   # rupees; SETUP covers machine setup and timing
RUN18 = os.path.join(HERE, 'runs', '4b_v6e', 'samples.jsonl')
VEV2 = os.environ.get('CALIB_VEV2', os.path.join(HERE, '..', 'examples', 'verilogeval_v2_reworded_v2.jsonl'))
PARALLEL = int(os.environ.get('PARALLEL', 36))  # problems in flight over all settings of a round
EVERY = float(os.environ.get('CALIB_EVERY', 60))  # seconds between status pages


def read_jsonl(path):
    """Rows of a file that another process may be appending to: an unfinished last line is skipped."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.endswith('\n')]


def load_json(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def save(path, text):
    """Replace the file in one step, so a reader never sees half of it."""
    with open(path + '.tmp', 'w') as f:
        f.write(text)
    os.replace(path + '.tmp', path)


# ---- problems ----

def pick():
    """Choose the problems of every round: no overlap, clocked share as in VerilogEval, every usable FSM included."""
    from concurrent.futures import ThreadPoolExecutor
    import fsm_check
    import fsm_set
    from chipmate.cross_verify import behaviour_vote, parse_ports
    clocked = lambda code: bool(re.search(r'posedge|negedge', code))
    ve = [json.loads(l) for l in open(VEV2)]
    share = sum(clocked(p['ref_sv']) for p in ve) / len(ve)
    seen, pools = set(), collections.defaultdict(list)
    items = fsm_check.load_items(lambda it: it['source'] == 'verithoughts')
    random.Random(0).shuffle(items)
    for it in items:
        if it['spec'] in seen:
            continue
        seen.add(it['spec'])
        pools['fsm' if fsm_set.is_fsm(it['spec'], it['verilog']) else 'seq' if clocked(it['verilog']) else 'comb'].append(it)

    def usable(it):
        """The spec names every port, a clock is called clk (the only name the vote drives as one), and the reference
        passes both the grader and the vote's own simulation."""
        try:
            ports = [n for ps in parse_ports(it['ref_ports']) for n, _ in ps]
            return (all(re.search(rf'\b{re.escape(n)}\b', it['spec']) for n in ports)
                    and clocked(it['verilog']) == any(n.lower() == 'clk' for n in ports)
                    and fsm_check.grade(it, it['verilog']) == 'pass'
                    and behaviour_vote(it['ref_ports'], [it['verilog']], []) is not None)
        except TypeError:  # parameterised widths parse_ports can't resolve
            return False

    total = sum(SIZES.values())
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        ok = lambda its: [it for it, good in zip(its, pool.map(usable, its)) if good]
        fsm = ok(pools['fsm'])
        n_fsm_clk = sum(clocked(it['verilog']) for it in fsm)
        need = {'seq': round(total * share) - n_fsm_clk}
        need['comb'] = total - len(fsm) - need['seq']
        good = {'fsm': fsm, **{k: ok(pools[k][:int(n * 1.3)])[:n] for k, n in need.items()}}
    assert len(good['seq']) == need['seq'] and len(good['comb']) == need['comb'], 'not enough usable problems'
    # Deal each category out in proportion to the round sizes.
    out, kind = {r: [] for r in SIZES}, {}
    for k, its in good.items():
        at = 0
        for i, (r, n) in enumerate(SIZES.items()):
            end = len(its) if i == len(SIZES) - 1 else at + round(len(its) * n / total)
            out[r] += [it['id'] for it in its[at:end]]
            at = end
        kind.update({it['id']: k for it in its})
    for ids in out.values():
        random.Random(1).shuffle(ids)
    save(PROBLEMS, json.dumps({'rounds': out, 'kind': kind}, indent=0) + '\n')
    for r, ids in out.items():
        print(r, len(ids), dict(collections.Counter(kind[i] for i in ids)))


def round_ids(rnd):
    if rnd == 'final':
        return [json.loads(l)['task_id'] for l in open(VEV2)]
    ids = load_json(PROBLEMS)['rounds'][rnd]
    if rnd == 'round2':
        ids = ids[:load_json(os.path.join(RUNS, 'size.json'), {'round2': len(ids)})['round2']]
    return ids


def arms(rnd):
    """Setting directory -> (temperature, top_k, log-probabilities on) for one round."""
    logging = load_json(os.path.join(RUNS, 'logprobs.json'), True)
    if rnd == 'timing':
        return {'logging_on': (*SETTINGS[CURRENT], True), 'logging_off': (*SETTINGS[CURRENT], False)}
    if rnd == 'round1':
        return {n: (*s, logging) for n, s in SETTINGS.items()}
    src = {'round2': 'round1', 'final': 'round2'}[rnd]
    d = load_json(os.path.join(RUNS, src, 'decision.json'))
    if not d or not d['go']:
        sys.exit(f'{rnd} needs a setting that won {src}: run `calibrate.py report {src}` first' if not d
                 else f'{rnd} is not needed: {d["why"]}')
    names = [CURRENT, d['setting']] if rnd == 'round2' else [d['setting']]
    return {n: (*SETTINGS[n], logging) for n in names}


# ---- running ----

def child(rnd, name):
    """One setting of one round, in this process: fsm_check (VerilogEval: vev2_framework) with every job logged."""
    out = os.environ['OUT_DIR']
    ev = open(os.path.join(out, 'events.jsonl'), 'a')
    try:
        fcntl.flock(ev, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held until exit: two writers would generate everything twice
    except BlockingIOError:
        sys.exit(f'{rnd}/{name} is already running in another process')
    path = os.path.join(out, 'samples.jsonl')
    if os.path.exists(path):  # a kill in the middle of a write leaves half a line: drop it, that job runs again
        with open(path, 'rb+') as f:
            f.truncate(f.read().rfind(b'\n') + 1)

    def log(**k):
        ev.write(json.dumps({'t': round(time.time(), 1), **k}) + '\n')
        ev.flush()

    import vev2_framework as vf
    gen = vf.gen_one

    def gen_one(tid, question, ref_sv, v, p, seed):
        log(ev='start', id=tid, seed=seed)
        t0 = time.time()
        res = gen(tid, question, ref_sv, v, p, seed)
        log(ev='end', id=tid, seed=seed, secs=round(time.time() - t0, 1), ok=res is not None)
        return res
    vf.gen_one = gen_one
    log(ev='session', pid=os.getpid())
    if rnd == 'final':
        return vf.main()
    import fsm_check
    want = {i: n for n, i in enumerate(round_ids(rnd))}
    items = sorted(fsm_check.load_items(lambda it: it['id'] in want), key=lambda it: want[it['id']])

    def summarize(items, by_item, ref_ok):
        return f'{name}: {sum(map(len, by_item.values()))} of {len(items)} done; see calibrate.py report {rnd}'
    fsm_check.main(items, summarize)


def check_models():
    """vLLM fills in sampling values a request leaves out from the model's generation_config.json; say what it holds."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE as cache
    except ImportError:
        return 'model defaults not checked (no huggingface_hub here)'
    out = []
    for a in 'VP':
        snaps = os.path.join(cache, f'models--core12345--ChipMATE-{a}-4B', 'snapshots')
        found = [os.path.join(d, 'generation_config.json') for d, _, fs in os.walk(snaps) if 'generation_config.json' in fs]
        conf = load_json(found[0], {}) if found else {}
        held = {k: conf[k] for k in ('temperature', 'top_k', 'top_p', 'min_p', 'repetition_penalty') if k in conf}
        out.append(f'{a}: {held or ("none" if found else "file not found")}')
    return 'sampling defaults set by the models: ' + '; '.join(out)


def run(rnd, price):
    plan = arms(rnd)
    os.makedirs(RUNS, exist_ok=True)
    meta = {'round': rnd, 'price': price or (load_json(os.path.join(RUNS, 'now.json')) or {}).get('price', 0)}
    save(os.path.join(RUNS, 'now.json'), json.dumps(meta))
    print(check_models(), flush=True)
    def stop(sig, _):
        sys.exit(f'stopped by {signal.Signals(sig).name}; repeat the same command to continue')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        # A shell starts background jobs with SIGINT ignored, so it is set here too; nohup's ignored SIGHUP is respected.
        if sig != signal.SIGHUP or signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, stop)
    # The two timing arms run one after the other, so each has the GPU to itself; settings that compete run together.
    batches = [[n] for n in plan] if rnd == 'timing' else [list(plan)]
    for batch in batches:
        procs = {}
        try:
            for name in batch:
                procs[name] = launch(rnd, name, plan[name], len(batch))
            last = time.time()
            while True:
                alive = [n for n, p in procs.items() if p.poll() is None]
                if not alive or time.time() - last >= EVERY:
                    now = time.time()
                    snapshot(rnd, now - last, alive)
                    last = now
                if not alive:
                    break
                time.sleep(min(1, EVERY))
        finally:  # a stop or a crash here must not leave settings running unseen
            for p in procs.values():
                if p.poll() is None:
                    p.terminate()
            for p in procs.values():
                p.wait()
        bad = [n for n, p in procs.items() if p.returncode]
        if bad:
            sys.exit(f'FAILED: {bad}. Read runs/calib/{rnd}/<setting>/log.txt, then repeat the same command to continue.')
    missing = {n: a['total'] - a['done'] for n, a in state(rnd)['arms'].items() if a['done'] < a['total']}
    if missing:
        sys.exit(f'NOT COMPLETE, generations failed: {missing}. Repeat the same command to retry only those.')
    print(f'{rnd} complete. Next: python3 calibrate.py report {rnd}')


def launch(rnd, name, setting, n_arms):
    temp, top_k, logging = setting
    out = os.path.join(RUNS, rnd, name)
    os.makedirs(out, exist_ok=True)
    # Run 18's settings; every other CHIPMATE_ switch is dropped so a stray export can't change an arm.
    conf = {'N_INNER': '6', 'MAX_TURNS': '2', 'CHIPMATE_VOTE': '1', 'CHIPMATE_RETRY_FRESH': '1',
            'NUM_VERIFY_TESTS': os.environ.get('NUM_VERIFY_TESTS', '1000'), 'N_SAMPLES': '10' if rnd == 'final' else '1',
            'TEMPERATURE': str(temp), 'CHIPMATE_TOP_K': str(top_k), **({'CHIPMATE_LOGPROBS': '1'} if logging else {})}
    path = os.path.join(out, 'config.json')
    old = load_json(path)
    if old and old['settings'] != conf:
        sys.exit(f'{path} was started with other settings ({old["settings"]}); move that folder away first')
    if not old:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
        save(path, json.dumps({'settings': conf, 'commit': commit, 'started': time.strftime('%F %T')}, indent=1))
    env = {k: v for k, v in os.environ.items() if not k.startswith('CHIPMATE_') and k != 'LIMIT'}
    env.update(conf, OUT_DIR=out, INPUT=os.path.abspath(VEV2), PARALLEL=str(max(1, PARALLEL // n_arms)))
    with open(os.path.join(out, 'log.txt'), 'a') as log:
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), '_child', rnd, name], env=env, stdout=log,
                                stderr=subprocess.STDOUT)


# ---- status ----

def gauge(url):
    """The few vLLM metrics that show whether a server is the bottleneck; None when it doesn't answer."""
    try:
        text = urllib.request.urlopen(url.rsplit('/v1', 1)[0] + '/metrics', timeout=3).read().decode()
    except OSError:
        return None
    get = lambda *names: next((sum(map(float, v)) for n in names
                               if (v := re.findall(rf'^vllm:{n}(?:\{{.*\}})? (\S+)$', text, re.M))), None)
    return {'running': get('num_requests_running'), 'waiting': get('num_requests_waiting'),
            'kv': get('kv_cache_usage_perc', 'gpu_cache_usage_perc'), 'tokens': get('generation_tokens_total')}


def arm_state(rnd, name, total):
    """Everything the status page and the reports say about one setting."""
    d = os.path.join(RUNS, rnd, name)
    rows, events = read_jsonl(os.path.join(d, 'samples.jsonl')), read_jsonl(os.path.join(d, 'events.jsonl'))
    n = len(rows)
    last = max((i for i, e in enumerate(events) if e['ev'] == 'session'), default=0)
    now_ev = events[last:]
    ended = {(e['id'], e['seed']) for e in now_ev if e['ev'] == 'end'}
    flying = [(e['id'], round(time.time() - e['t'])) for e in now_ev if e['ev'] == 'start' and (e['id'], e['seed']) not in ended]
    good = [e for e in now_ev if e['ev'] == 'end' and e['ok']]
    span = time.time() - now_ev[0]['t'] if now_ev else 0
    answers = [s for r in rows for t in r['turn_logs'] for s in t.get('v_stats', []) + t.get('p_stats', []) if s]
    toks = [s['tokens'] for s in answers if s['tokens'] is not None]
    share = lambda k: round(100 * k / n, 1) if n else None
    kinds = collections.defaultdict(list)
    if rnd != 'final':
        kind = load_json(PROBLEMS)['kind']
        for r in rows:
            kinds[kind[r['id']]].append(r['verdict'] == 'pass')
    verdicts = collections.Counter(r['verdict'] for r in rows)
    return {'done': n, 'total': total, 'running': len(flying), 'oldest': sorted(flying, key=lambda x: -x[1])[:3],
            'failed': sum(e['ev'] == 'end' and not e['ok'] for e in now_ev),
            'eta_min': round(span / len(good) * (total - n) / 60, 1) if good else None,
            'last_end': max((e['t'] for e in events if e['ev'] == 'end'), default=None),
            'pass': share(verdicts['pass']), 'verdicts': dict(verdicts), 'agreed': share(sum(r['matched'] for r in rows)),
            'round_two': share(sum(r['turns_used'] > 1 for r in rows)),
            'by_kind': {k: [sum(v), len(v)] for k, v in sorted(kinds.items())},
            'job_secs': round(statistics.mean(e['secs'] for e in events if e['ev'] == 'end' and e['ok']), 1) if
            any(e['ev'] == 'end' and e['ok'] for e in events) else None,
            'tokens_per_answer': round(statistics.mean(toks)) if toks else None,
            'tokens_per_run': round(sum(toks) / n) if n else None,
            'tok_per_s': round(sum(toks) / sum(s['secs'] for s in answers), 2) if toks else None,
            'cut': round(100 * sum(s['cut'] for s in answers) / len(answers), 1) if answers else None}


def scores(rnd, name):
    """Problem -> share of its samples that passed."""
    by = collections.defaultdict(list)
    for r in read_jsonl(os.path.join(RUNS, rnd, name, 'samples.jsonl')):
        by[r.get('id', r['task_id'])].append(r['verdict'] == 'pass')
    return {t: statistics.mean(v) for t, v in by.items()}


def gap(base, new):
    """Paired gap new - base in points with its 95% interval, over the problems both have finished."""
    from compare_runs import boot
    ids = sorted(set(base) & set(new))
    return (*boot(base, new, ids, 4000), len(ids))


def state(rnd):
    total = len(round_ids(rnd)) * (10 if rnd == 'final' else 1)
    return {'round': rnd, 'arms': {n: arm_state(rnd, n, total) for n in arms(rnd)}}


def page(s):
    """One status page as text."""
    n, tot = (sum(a[k] for a in s['arms'].values()) for k in ('done', 'total'))
    etas = [a['eta_min'] for a in s['arms'].values() if a['eta_min'] is not None]
    num = lambda x, f='{:.1f}': '-' if x is None else f.format(x)
    out = [f'{s["time"]}  {s["round"]}: {n}/{tot} runs done ({100 * n / tot:.0f}%)  '
           + (f'RUNNING: {", ".join(s["alive"])}' if s['alive'] else 'NOT RUNNING')
           + (f'  about {max(etas):.0f} min left' if etas and s['alive'] and n < tot else ''),
           f'GPU time in runs so far: {s["hours"]:.2f} h' + (f' = Rs {s["hours"] * s["price"]:.0f} at Rs {s["price"]}/h'
                                                            if s['price'] else ' (no --price given)')
           + '; setup and idle time not counted', '',
           f'{"setting":13} {"done":>9} {"now":>4} {"failed":>6} {"ETA min":>7} | {"pass%":>5} {"agree%":>6} {"2nd rd%":>7} '
           f'{"cfail%":>6} | {"s/run":>6} {"tok/ans":>7} {"cut%":>5}   pass by type']
    for name, a in s['arms'].items():
        cf = 100 * a['verdicts'].get('compile_fail', 0) / a['done'] if a['done'] else None
        out.append(f'{name:13} {a["done"]:>4}/{a["total"]:<4} {a["running"]:>4} {a["failed"]:>6} {num(a["eta_min"], "{:.0f}"):>7} | '
                   f'{num(a["pass"]):>5} {num(a["agreed"]):>6} {num(a["round_two"]):>7} {num(cf):>6} | {num(a["job_secs"]):>6} '
                   f'{num(a["tokens_per_answer"], "{}"):>7} {num(a["cut"]):>5}   '
                   + '  '.join(f'{k} {p}/{m}' for k, (p, m) in a['by_kind'].items()))
    if s['gaps']:
        out += ['', 'Gap to the current setting so far, same problems (do not stop or switch on these):']
        out += [f'  {k:13} {d:+5.1f} points  [{lo:+.1f}, {hi:+.1f}]  over {m} problems' for k, (d, lo, hi, m) in s['gaps'].items()]
    out += ['', 'Servers:']
    for k, g in s['servers'].items():
        out.append(f'  {k}: ' + ('NO ANSWER' if g is None else
                   f'{num(g["running"], "{:.0f}")} generating, {num(g["waiting"], "{:.0f}")} waiting, cache '
                   f'{num(None if g["kv"] is None else 100 * g["kv"], "{:.0f}")}% full, {num(g.get("tok_s"), "{:.0f}")} tokens/s'))
    out.append(f'  GPU: {s["gpu"] or "nvidia-smi not available"}')
    old = sorted(((sec, name, i) for name, a in s['arms'].items() if name in s['alive'] for i, sec in a['oldest']), reverse=True)[:5]
    if old:
        out += ['', 'Longest-running jobs now:'] + [f'  {sec:>5} s  {name:13} {i}' for sec, name, i in old]
    return '\n'.join(out) + '\n'


def snapshot(rnd, dt, alive, write=True):
    """Collect the current state; with write, append it to progress.jsonl and rewrite status.txt."""
    hist = read_jsonl(os.path.join(RUNS, 'progress.jsonl'))
    s = {'time': time.strftime('%F %T'), 't': time.time(), 'dt': round(dt, 1), 'alive': alive, **state(rnd)}
    for n, a in s['arms'].items():
        if n not in alive:  # starts without an end are then jobs that were cut off, not running ones
            a['running'], a['oldest'] = 0, []
    s['price'] = (load_json(os.path.join(RUNS, 'now.json')) or {}).get('price', 0)
    s['hours'] = round((sum(h['dt'] for h in hist) + dt) / 3600, 4)
    s['gaps'] = {}
    if CURRENT in s['arms']:
        base = scores(rnd, CURRENT)
        for n in s['arms']:
            new = scores(rnd, n) if n != CURRENT else {}
            if set(base) & set(new):
                s['gaps'][n] = gap(base, new)
    s['servers'] = {k: gauge(os.environ.get(f'{k}_URL', f'http://localhost:{p}/v1')) for k, p in (('V', 8001), ('P', 8002))}
    for k, g in s['servers'].items():
        prev = hist[-1]['servers'].get(k) if hist else None
        if g and prev and None not in (g['tokens'], prev['tokens']) and s['t'] > hist[-1]['t']:
            g['tok_s'] = max(0, g['tokens'] - prev['tokens']) / (s['t'] - hist[-1]['t'])
    try:
        s['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
                                  capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        s['gpu'] = ''
    text = page(s)
    if write:
        with open(os.path.join(RUNS, 'progress.jsonl'), 'a') as f:
            f.write(json.dumps(s) + '\n')
        save(os.path.join(RUNS, 'status.txt'), text)
        print(text, flush=True)
    return text


def is_running(rnd, name):
    path = os.path.join(RUNS, rnd, name, 'events.jsonl')
    if not os.path.exists(path):
        return False
    with open(path) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return False
        except BlockingIOError:  # its process holds the lock
            return True


def status():
    now = load_json(os.path.join(RUNS, 'now.json'))
    if not now:
        sys.exit('nothing has been started yet')
    for r in ROUNDS[:ROUNDS.index(now['round'])]:  # one line per finished round
        d = load_json(os.path.join(RUNS, r, 'decision.json'))
        if d:
            print(f'{r}: {d["why"]}')
    print(snapshot(now['round'], 0, [n for n in arms(now['round']) if is_running(now['round'], n)], write=False))


# ---- decisions (rules fixed before any result) ----

def decide(rnd, by_arm):
    """{'go': run the next stage?, 'setting', 'why'} from problem scores per setting."""
    base = by_arm[CURRENT]
    gaps = {n: gap(base, s) for n, s in by_arm.items() if n != CURRENT}
    best = max(gaps, key=lambda n: gaps[n][0])
    d, lo, hi, n = gaps[best]
    seen = f'{best} is {d:+.1f} points [{lo:+.1f}, {hi:+.1f}] against {CURRENT} over {n} problems'
    if rnd == 'round1':
        go = d > 0
        why = f'{seen}; ' + ('it goes to round 2' if go else 'no new setting beats the current one: keep it and stop')
    else:
        go = lo > 0
        why = f'{seen}; ' + ('switch to it' if go else 'the interval is not above 0: keep the current setting')
    return {'go': go, 'setting': best if go else CURRENT, 'why': why, 'gaps': gaps}


def affordable(secs_per_run, price):
    """Round 2 problems the budget allows after round 1 and VerilogEval, at most 925."""
    cost = secs_per_run / 3600 * price
    left = BUDGET - SETUP - cost * (len(SETTINGS) * SIZES['round1'] + 1560)
    return cost, max(0, min(SIZES['round2'], int(left / (2 * cost))))


def report(rnd):
    s = state(rnd)
    short = {n: f'{a["done"]}/{a["total"]}' for n, a in s['arms'].items() if a['done'] < a['total']}
    if short:
        sys.exit(f'{rnd} is not finished, so nothing is decided: {short}')
    print(snapshot(rnd, 0, [], write=False))
    if rnd == 'timing':
        on, off = (s['arms'][k] for k in ('logging_on', 'logging_off'))
        slow = 100 * (1 - on['tok_per_s'] / off['tok_per_s'])
        price = load_json(os.path.join(RUNS, 'now.json'))['price']
        # All jobs of an arm are in flight together, so runs finish at (jobs in flight) / (mean job time).
        secs = statistics.mean([on['job_secs'], off['job_secs']]) / min(PARALLEL, SIZES['timing'])
        print(f'Log-probability logging: {on["tok_per_s"]} against {off["tok_per_s"]} tokens/s per answer, {slow:+.1f}% slower. '
              + ('ASK THE USER whether to keep it (over 5%): `calibrate.py logging off` drops it.' if slow > 5 else 'It stays on.'))
        if not price:
            sys.exit('give the hourly price once (run timing --price N) to size round 2')
        cost, n2 = affordable(secs, price)
        print(f'About {secs:.1f} s and Rs {cost:.3f} per run (rough: 60 runs). Budget Rs {BUDGET} allows {n2} problems in round 2.')
        if n2 < MIN_ROUND2:
            sys.exit(f'STOP and ask the user: under {MIN_ROUND2} problems round 2 can only see gaps above about 4 points.')
        if any(os.path.exists(os.path.join(RUNS, r)) for r in ('round1', 'round2')):
            sys.exit('round 1 has started, so round 2 keeps its size')
        save(os.path.join(RUNS, 'size.json'), json.dumps({'round2': n2, 'rupees_per_run': cost}))
        return
    if rnd == 'final':
        name = next(iter(s['arms']))
        base = collections.defaultdict(list)
        for r in read_jsonl(RUN18):
            base[r['task_id']].append(r['verdict'] == 'pass')
        base, new = {t: statistics.mean(v) for t, v in base.items()}, scores(rnd, name)
        d, lo, hi, n = gap(base, new)
        print(f'VerilogEval v2 pass@1: {name} {100 * statistics.mean(new.values()):.1f}, run 18 {100 * statistics.mean(base.values()):.1f}; '
              f'gap {d:+.1f} [{lo:+.1f}, {hi:+.1f}] over {n} problems')
        return
    d = decide(rnd, {n: scores(rnd, n) for n in s['arms']})
    save(os.path.join(RUNS, rnd, 'decision.json'), json.dumps(d, indent=1))
    print('DECISION:', d['why'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('pick')
    sub.add_parser('status')
    r = sub.add_parser('run')
    r.add_argument('round', choices=ROUNDS)
    r.add_argument('--price', type=float, help='rupees per GPU hour; remembered for later rounds')
    sub.add_parser('report').add_argument('round', choices=ROUNDS)
    sub.add_parser('logging').add_argument('state', choices=['on', 'off'])
    c = sub.add_parser('_child')
    c.add_argument('round')
    c.add_argument('name')
    a = ap.parse_args()
    if a.cmd == 'pick':
        pick()
    elif a.cmd == 'status':
        status()
    elif a.cmd == 'run':
        run(a.round, a.price)
    elif a.cmd == 'report':
        report(a.round)
    elif a.cmd == 'logging':
        save(os.path.join(RUNS, 'logprobs.json'), json.dumps(a.state == 'on'))
    else:
        child(a.round, a.name)


if __name__ == '__main__':
    main()
