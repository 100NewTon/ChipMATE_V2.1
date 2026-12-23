"""VEv2 paper-fair: chipmate framework V+P+xverify with NO PERTURBATION.

Identical to vev2_framework.py except:
- No `build_rename_map` / no port renames at all
- No module rename (TopModule kept as-is)
- temp=1.0 (paper-stated)
- Grades each answer twice: with the benchmark's own testbench (`verdict`, official_tb.py)
  and with the repo's generated random testbench (`verdict_synth`, synth_tb below)

This is the paper-fair baseline. Result expected to be high (memorization).
Subsequent strict-TB enforcement / bug fixes paper-fairly bring down to paper.
"""
import os, sys, json, re, math, time, subprocess, tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)
from chipmate.backends import OpenAICompatBackend
from chipmate.inference import run_problem
from chipmate.cross_verify import run_tool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from official_tb import score_vev2

# Configuration comes from environment variables (defaults = paper protocol, 4B models).
INPUT = os.path.abspath(os.environ.get('INPUT', os.path.join(REPO_ROOT, 'examples/verilogeval_v2_reworded_v2.jsonl')))
OUT_DIR = os.path.abspath(os.environ['OUT_DIR'])  # required: one directory per run
OUT_SAMPLES = f'{OUT_DIR}/samples.jsonl'

V_URL = os.environ.get('V_URL', 'http://localhost:8001/v1')
P_URL = os.environ.get('P_URL', 'http://localhost:8002/v1')
V_MODEL = os.environ.get('V_MODEL', 'core12345/ChipMATE-V-4B')
P_MODEL = os.environ.get('P_MODEL', 'core12345/ChipMATE-P-4B')

N_SAMPLES = int(os.environ.get('N_SAMPLES', 10))
N_INNER = int(os.environ.get('N_INNER', 3))
MAX_TURNS = int(os.environ.get('MAX_TURNS', 3))
NUM_VERIFY_TESTS = int(os.environ.get('NUM_VERIFY_TESTS', 1000))
TEMPERATURE = float(os.environ.get('TEMPERATURE', 1.0))
PARALLEL_PROBLEMS = int(os.environ.get('PARALLEL', 8))

# VerilogEval's own testbenches: dataset_spec-to-rtl from github.com/NVlabs/verilog-eval
VEV2_TESTS = os.path.abspath(os.environ.get('VEV2_TESTS', os.path.join(REPO_ROOT, '..', 'data', 'verilog-eval', 'dataset_spec-to-rtl')))

RESERVED = {'clk', 'clock', 'rst', 'rst_n', 'reset', 'reset_n', 'resetn', 'aresetn', 'arst'}


def parse_ports(ref_sv):
    m = re.search(r'module\s+\w+\s*\((.*?)\)\s*;', ref_sv, re.DOTALL)
    if not m: return []
    ports = []
    for tok in re.finditer(
        r'(input|output|inout)\s+(?:reg|wire|logic)?\s*(?:signed\s+)?(?:\[[^\]]+\]\s*)?(\w+)',
        m.group(1)):
        ports.append((tok.group(1), tok.group(2)))
    return ports


def synth_tb(ref_sv):
    """Generate stimulus TB. RefModule vs DUTModule, random stimulus."""
    ports = parse_ports(ref_sv)
    if not ports: return None
    inputs  = [(d,n) for d,n in ports if d == 'input']
    outputs = [(d,n) for d,n in ports if d == 'output']
    has_clk = any(n in ('clk','clock') for _,n in inputs)
    def width(n):
        m = re.search(rf'(?:input|output|inout)\s+(?:reg|wire|logic)?\s*(?:signed\s+)?(\[[^\]]+\])?\s*{re.escape(n)}\b', ref_sv)
        if m and m.group(1):
            parts = m.group(1).strip('[] ').split(':')
            try: return abs(int(parts[0])-int(parts[1]))+1
            except: pass
        return 1
    lines = ['`timescale 1ns/1ps', 'module tb();']
    if has_clk: lines += ['reg clk=0;', 'initial forever #5 clk=~clk;']
    for _,n in inputs:
        if n in ('clk','clock'): continue
        lines.append(f'reg [{width(n)-1}:0] {n};')
    for _,n in outputs:
        lines.append(f'wire [{width(n)-1}:0] {n}_ref, {n}_dut;')
    def conn(suffix=''):
        cs = []
        for d,n in ports:
            if n in ('clk','clock'): cs.append(f'.{n}(clk)')
            elif d == 'output': cs.append(f'.{n}({n}{suffix})')
            else: cs.append(f'.{n}({n})')
        return ', '.join(cs)
    lines += [f'RefModule ref_inst({conn("_ref")});', f'DUTModule dut_inst({conn("_dut")});']
    lines += ['integer errors=0, total=0, i;', 'initial begin']
    for _,n in inputs:
        if n in ('rst_n','reset_n','resetn','aresetn'): lines += [f'  {n}=0;']
        elif n in ('rst','reset','arst'): lines += [f'  {n}=1;']
        elif n in ('clk','clock'): pass
        else: lines += [f'  {n}=0;']
    if has_clk: lines += ['  @(posedge clk); @(posedge clk);']
    for _,n in inputs:
        if n in ('rst_n','reset_n','resetn','aresetn'): lines += [f'  {n}=1;']
        elif n in ('rst','reset','arst'): lines += [f'  {n}=0;']
    if has_clk: lines += ['  @(posedge clk);']
    lines += ['  for (i=0; i<200; i=i+1) begin']
    for _,n in inputs:
        if n in RESERVED: continue
        lines += [f'    {n} = $random;']
    if has_clk: lines += ['    @(posedge clk);', '    #1;']
    else: lines += ['    #1;']
    cond = ' || '.join(f'({n}_ref !== {n}_dut)' for _,n in outputs)
    lines += [f'    total = total + 1;', f'    if ({cond}) errors = errors + 1;', '  end']
    lines += ['  $display("Mismatches: %0d in %0d samples", errors, total);',
              '  if (errors==0) $display("STRICT_PASS");',
              '  else $display("STRICT_FAIL (%0d)", errors);', '  $finish;', 'end',
              'initial begin', '  #500000; $display("TIMEOUT");',
              '  $display("Mismatches: 9999 in 0 samples"); $finish;', 'end', 'endmodule']
    return '\n'.join(lines)


def score(candidate, ref, tb):
    if not candidate or 'module' not in candidate: return 'no_code'
    # rename candidate's first module to DUTModule, ref's to RefModule
    code = re.sub(r'\bmodule\s+\w+', 'module DUTModule', candidate, count=1)
    refr = re.sub(r'\bmodule\s+\w+', 'module RefModule', ref, count=1)
    with tempfile.TemporaryDirectory() as td:
        open(f'{td}/dut.sv','w').write(code)
        open(f'{td}/ref.sv','w').write(refr)
        open(f'{td}/tb.sv','w').write(tb)
        try:
            r = run_tool(['iverilog','-g2012','-o','s.vvp','-s','tb','dut.sv','ref.sv','tb.sv'], 30, cwd=td)
            if r.returncode != 0: return 'compile_fail'
            sim = subprocess.run(['vvp','s.vvp'], cwd=td, capture_output=True, text=True, timeout=30)
            out = sim.stdout
            if 'STRICT_PASS' in out: return 'pass'
            m = re.search(r'Mismatches:\s*(\d+)\s+in\s+(\d+)', out)
            if m and int(m.group(1))==0 and int(m.group(2))>0: return 'pass'
            return 'mismatch'
        except subprocess.TimeoutExpired: return 'timeout'


def official(prob, verilog):
    t = prob['task_id']
    return score_vev2(verilog, open(f'{VEV2_TESTS}/{t}_test.sv').read(), open(f'{VEV2_TESTS}/{t}_ref.sv').read())


def passk(c, n, k):
    if n - c < k: return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def gen_one(task_id, question, ref_sv, v, p, seed):
    try:
        r = run_problem(task_id=task_id, question=question, ref_sv=ref_sv,
                        v_backend=v, p_backend=p, n=N_INNER, max_turns=MAX_TURNS,
                        num_verify_tests=NUM_VERIFY_TESTS, temperature=TEMPERATURE,
                        seed=seed)
        return r
    except Exception as e:
        # Not saved, so a re-run retries it instead of counting a server error as a wrong answer.
        sys.stderr.write(f'[{task_id} s={seed}] generation failed: {e}\n')
        return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'config: input={INPUT} out={OUT_DIR} V={V_MODEL} P={P_MODEL} n_samples={N_SAMPLES} n_inner={N_INNER} max_turns={MAX_TURNS} verify_tests={NUM_VERIFY_TESTS} temp={TEMPERATURE} top_k={os.environ.get("CHIPMATE_TOP_K", "not sent")} logprobs={bool(os.environ.get("CHIPMATE_LOGPROBS"))} max_tokens={os.environ.get("CHIPMATE_MAX_TOKENS", 4096)} no_backtrack={bool(os.environ.get("CHIPMATE_NO_BACKTRACK"))} memory={os.environ.get("CHIPMATE_MEMORY", "off")} lib_min_score={os.environ.get("CHIPMATE_LIB_MIN_SCORE", 0)} vote={bool(os.environ.get("CHIPMATE_VOTE"))} compile_repair={bool(os.environ.get("CHIPMATE_COMPILE_REPAIR"))} lint={bool(os.environ.get("CHIPMATE_LINT"))} lint_pick={bool(os.environ.get("CHIPMATE_LINT_PICK"))} feedback_history={bool(os.environ.get("CHIPMATE_FEEDBACK_HISTORY"))} retry_fresh={bool(os.environ.get("CHIPMATE_RETRY_FRESH"))} retry_memory={os.environ.get("CHIPMATE_RETRY_MEMORY", "off")}', file=sys.stderr)
    probs = [json.loads(l) for l in open(INPUT)]
    print(f'VEv2 framework REWORDED_V2 (no perturb, temp={TEMPERATURE}): {len(probs)} problems × {N_SAMPLES} samples', file=sys.stderr)

    v = OpenAICompatBackend(model=V_MODEL, api_key='EMPTY', base_url=V_URL)
    p = OpenAICompatBackend(model=P_MODEL, api_key='EMPTY', base_url=P_URL)

    if not os.path.isdir(VEV2_TESTS):
        sys.exit(f'VerilogEval testbenches not found at {VEV2_TESTS}; set VEV2_TESTS')
    pre = {}
    for prob in probs:
        tb = synth_tb(prob['ref_sv'])
        pre[prob['task_id']] = (prob['question'], prob['ref_sv'], tb)
    by_id = {prob['task_id']: prob for prob in probs}
    # Problems whose reference design fails its own testbench here: no answer can pass them.
    with ThreadPoolExecutor(max_workers=8) as pool:
        ref_ok = dict(zip(by_id, pool.map(lambda pr: official(pr, pr['ref_sv']) == 'pass', probs)))
    if not all(ref_ok.values()):
        print(f'  reference fails its own testbench: {[t for t, ok in ref_ok.items() if not ok]}', file=sys.stderr)

    done = set()
    if os.path.exists(OUT_SAMPLES):
        for l in open(OUT_SAMPLES):
            try: r=json.loads(l); done.add((r['task_id'], r['seed']))
            except: pass

    jobs = []
    for prob in probs:
        for s in range(N_SAMPLES):
            if (prob['task_id'], s) in done: continue
            jobs.append((prob['task_id'], s))
    print(f'  {len(jobs)} jobs todo (resume {len(done)})', file=sys.stderr)

    f = open(OUT_SAMPLES, 'a')
    by_prob = defaultdict(list)
    if os.path.exists(OUT_SAMPLES):
        for l in open(OUT_SAMPLES):
            try: r=json.loads(l); by_prob[r['task_id']].append((r['verdict'], r.get('verdict_synth')))
            except: pass

    t0 = time.time(); n_done = 0; n_failed = 0
    with ThreadPoolExecutor(max_workers=PARALLEL_PROBLEMS) as pool:
        futs = {pool.submit(gen_one, tid, pre[tid][0], pre[tid][1], v, p, s): (tid, s) for (tid, s) in jobs}
        for fut in as_completed(futs):
            tid, s = futs[fut]
            res = fut.result()
            if res is None:
                n_failed += 1
                continue
            rec = res.to_dict()  # keeps matched, best_match_rate, turn_logs, python for later analysis
            verilog = rec['verilog']
            verd = official(by_id[tid], verilog) if verilog else 'no_code'
            verd_synth = (score(verilog, pre[tid][1], pre[tid][2]) if pre[tid][2] else 'no_tb') if verilog else 'no_code'
            by_prob[tid].append((verd, verd_synth))
            f.write(json.dumps({'task_id': tid, 'seed': s, 'verdict': verd, 'verdict_synth': verd_synth, **rec}) + '\n')
            f.flush()
            n_done += 1
            if n_done % 10 == 0:
                el = time.time() - t0; rate = n_done / el
                eta = (len(jobs) - n_done) / rate if rate else 0
                sys.stderr.write(f'  [{n_done}/{len(jobs)}] rate={rate:.2f}/s eta={eta:.0f}s last={tid} s={s} v={verd}\n')
    f.close()

    def table(idx, ids):
        ids = [t for t in ids if by_prob.get(t)]
        if not ids: return 'no samples'
        p1 = sum(passk(sum(v[idx] == 'pass' for v in by_prob[t]), len(by_prob[t]), 1) for t in ids) / len(ids) * 100
        p5 = sum(passk(sum(v[idx] == 'pass' for v in by_prob[t]), len(by_prob[t]), min(5, len(by_prob[t]))) for t in ids) / len(ids) * 100
        return f'pass@1={p1:.1f}%  pass@5={p5:.1f}%  over {len(ids)} problems'

    print(f'\nV={V_MODEL} n_inner={N_INNER} max_turns={MAX_TURNS} verify_tests={NUM_VERIFY_TESTS} temp={TEMPERATURE} input={os.path.basename(INPUT)}')
    print(f'  problems with samples: {sum(1 for t in by_id if by_prob.get(t))}/{len(probs)}; generations failed this run: {n_failed} (not saved; re-run to retry)')
    print(f'  official testbench, all problems:        {table(0, list(by_id))}')
    print(f'  official testbench, reference passes:    {table(0, [t for t in by_id if ref_ok[t]])}')
    print(f'  repo random testbench (synth_tb):        {table(1, [t for t in by_id if pre[t][2]])}')
    print(f'  paper: Agents-4B 75.0 / 76.3, Agents-9B 80.1 / 82.4')


if __name__ == '__main__': main()
