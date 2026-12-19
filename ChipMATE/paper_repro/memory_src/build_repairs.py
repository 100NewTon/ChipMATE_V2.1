"""Repair-record memory (plan M4): build pass on the GPU, then record extraction on the Mac.

Build pass: the 4B pair at paper settings (3 pairs, 3 turns, 1 sample) on BUILD_N clean verified corpus items.
Every turn's candidates, the code each agent was shown and the feedback on it are logged (TurnLog), for both agents.
Python-side extraction (verified Python models, Python repair records) is not written yet; the logs hold what it needs.
  OUT_DIR=runs/4b_repair_build python3 memory_src/build_repairs.py
Extraction (no GPU): grade the code shown on each repair turn and that turn's candidates with the item's own
grader (fsm_check.grade). A record is kept only when the shown code fails and a candidate passes, so the fix is
confirmed by a testbench or the reference, never by agent agreement. Writes data/memory_src/repair_records.jsonl.
  python3 memory_src/build_repairs.py --extract runs/4b_repair_build
Clean items: not in the dev slice, every reference port named in the spec, no sky130 or FPGA primitive cells,
more than 8 reference lines. Half clocked (all FSMs first), half combinational, fixed seed.
"""
import collections, difflib, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('N_SAMPLES', '1')
os.environ.setdefault('OUT_DIR', os.path.join(HERE, '..', 'runs', '4b_repair_build'))
sys.path[:0] = [HERE]
import fsm_check, fsm_set  # noqa: E402
from chipmate.cross_verify import parse_ports  # noqa: E402
from chipmate.memory import is_dev  # noqa: E402

BUILD_N = int(os.environ.get('BUILD_N', 2000))
RECORDS = os.path.join(fsm_set.REPO, 'data', 'memory_src', 'repair_records.jsonl')
VENDOR = re.compile(r'sky130|TLATN|\bMUXF\d|\bFD[CRSE]E?\b|\bLUT\d\b|\bBUFG\b|\bIBUF')
# iverilog message classes seen in the VerilogEval runs (plan finding 4); first match wins
COMPILE_CLASSES = [('lvalue', r'not a valid l-value|procedural assignment'), ('undeclared', r'Unable to bind|not declared|undeclared'),
                   ('redeclared', r'already been declared'), ('port', r'is not a port|port .* of module'),
                   ('part_select', r'part select|cannot be indexed|scalar'), ('syntax', r'syntax error')]


def clean(it):
    if is_dev(it) or VENDOR.search(it['verilog']) or it['features']['loc'] <= 8:
        return False
    try:
        ins, outs = parse_ports(it['ref_ports'])
    except Exception:
        return False
    return bool(outs) and all(re.search(rf'(?<!\w){re.escape(n)}(?!\w)', it['spec']) for n, _ in ins + outs)


def select(n=BUILD_N, seed=0):
    items = [it for it in fsm_check.load_items(keep=lambda it: True) if clean(it)]
    rng = random.Random(seed)
    rng.shuffle(items)
    fsm = [it for it in items if fsm_set.is_fsm(it['spec'], it['verilog'])]
    taken = {it['id'] for it in fsm}
    seq = [it for it in items if it['id'] not in taken and re.search(r'posedge|negedge', it['verilog'])]
    taken |= {it['id'] for it in seq}
    comb = [it for it in items if it['id'] not in taken]
    clocked = (fsm + seq)[:n // 2]
    return clocked + comb[:n - len(clocked)]


def error_class(feedback):
    if feedback.startswith('Your Verilog failed to compile/run'):
        return 'compile:' + next((c for c, rx in COMPILE_CLASSES if re.search(rx, feedback, re.I)), 'other')
    if feedback.startswith('Verilog vs Python'):
        return 'mismatch'
    return None  # no usable signal (peer Python crashed, harness error)


def build_summary(items, by_item, ref_ok):
    rows = [r for r in map(json.loads, open(os.path.join(fsm_check.vf.OUT_DIR, 'samples.jsonl')))]
    turns = collections.Counter(r['turns_used'] for r in rows)
    by_src = collections.defaultdict(list)
    for r in rows:
        by_src[r['source']].append(r['verdict'] == 'pass')
    return '\n'.join([f'build pass: {len(rows)} samples over {len(by_item)} of {len(items)} items',
                      f'turns used: {dict(sorted(turns.items()))}',
                      *(f'  final pass rate {s:20s} {sum(v) / len(v) * 100:5.1f}  over {len(v)}' for s, v in sorted(by_src.items())),
                      'next, on the Mac: python3 memory_src/build_repairs.py --extract ' + fsm_check.vf.OUT_DIR])


def records_from(row, it):
    """The first testbench-confirmed fix in one sample, as a record, or None."""
    for tl in row.get('turn_logs', [])[1:]:
        cls = error_class(tl.get('v_feedback_in') or '')
        if not cls or not tl.get('v_carry_in') or fsm_check.grade(it, tl['v_carry_in']) == 'pass':
            continue
        fixed = next((c for c in tl.get('v_codes', []) if fsm_check.grade(it, c) == 'pass'), None)
        if fixed:
            diff = ''.join(difflib.unified_diff(tl['v_carry_in'].splitlines(True), fixed.splitlines(True), n=1))
            return dict(id=row['id'], source=row['source'], turn=tl['turn'], error_class=cls,
                        signals=sorted(set(re.findall(r"signal '(\w+)'", tl['v_feedback_in']))),
                        spec=it['spec'], feedback=tl['v_feedback_in'][:600], diff=diff[:800], fixed=fixed)
    return None


def extract(run_dir):
    items = {it['id']: it for it in fsm_check.load_items(keep=lambda it: True)}
    rows = [r for r in map(json.loads, open(os.path.join(run_dir, 'samples.jsonl'))) if r['id'] in items]
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        recs = [r for r in pool.map(lambda row: records_from(row, items[row['id']]), rows) if r]
    with open(RECORDS, 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    repair_turns = [tl for r in rows for tl in r.get('turn_logs', [])[1:]]
    lines = [f'{len(rows)} samples; {sum(r["turns_used"] > 1 for r in rows)} reached a repair turn; '
             f'{len(repair_turns)} repair turns; {len(recs)} confirmed fixes written to {RECORDS}',
             'by error class: ' + str(dict(collections.Counter(r['error_class'] for r in recs).most_common())),
             'by source: ' + str(dict(collections.Counter(r['source'] for r in recs).most_common()))]
    open(os.path.join(fsm_set.REPO, 'data', 'memory_src', 'repair_report.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    if '--extract' in sys.argv:
        extract(sys.argv[sys.argv.index('--extract') + 1])
    else:
        fsm_check.main(select(), build_summary)
