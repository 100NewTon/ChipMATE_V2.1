"""Sanity-check the official-testbench graders before spending GPU time.

Grades every reference design as its own candidate and lists the ones that fail
their own testbench; fails if any wrong candidate passes. Run: python3 check_graders.py
Measured with iverilog 13 (2026-12); setup.sh installs 13. Known failures: Prob099_m2014_q6c (its testbench checks ports Y2/Y4,
the spec and reference have Y1/Y3), radix2_div, ring_counter, clkgenerator.
Set VEV2_TESTS if the VerilogEval dataset is not at ../../data/verilog-eval/dataset_spec-to-rtl.
"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from official_tb import score_vev2, score_rtllm

EXAMPLES = os.path.join(HERE, '..', 'examples')
VEV2_TESTS = os.environ.get('VEV2_TESTS', os.path.join(HERE, '..', '..', 'data', 'verilog-eval', 'dataset_spec-to-rtl'))


def load(name):
    return [json.loads(l) for l in open(os.path.join(EXAMPLES, name))]


def main():
    bad = []
    vev2 = load('verilogeval_v2.jsonl')
    def v(r):
        test = open(os.path.join(VEV2_TESTS, f"{r['task_id']}_test.sv")).read()
        ref = open(os.path.join(VEV2_TESTS, f"{r['task_id']}_ref.sv")).read()
        same = ref == r['ref_sv']
        return r['task_id'], score_vev2(ref, test, ref), same
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(v, vev2))
    bad += [(t, verdict) for t, verdict, _ in res if verdict != 'pass']
    print(f'VerilogEval: {sum(x[1] == "pass" for x in res)}/{len(res)} references pass; '
          f'{sum(x[2] for x in res)}/{len(res)} jsonl ref_sv identical to dataset _ref.sv')

    rtllm = load('rtllm_v2.jsonl')
    def rt(r):
        return r['task_id'], score_rtllm(r['ref_sv'], r['module_name'], r['testbench'], r['tb_files'])
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(rt, rtllm))
    bad += [x for x in res if x[1] != 'pass']
    print(f'RTLLM: {sum(x[1] == "pass" for x in res)}/{len(res)} references pass')

    # Wrong candidates must not pass.
    zero = next(r for r in vev2 if r['task_id'] == 'Prob001_zero')
    test = open(os.path.join(VEV2_TESTS, 'Prob001_zero_test.sv')).read()
    wrong = [('vev2 zero driven 1', score_vev2("module TopModule(output zero);\n assign zero = 1'b1;\nendmodule", test, zero['ref_sv'])),
             ('vev2 garbage', score_vev2('not verilog', test, zero['ref_sv']))]
    add8 = next(r for r in rtllm if r['task_id'] == 'adder_8bit')
    wrong_add = re.sub(r'assign\s+sum\s*=', 'assign sum = ~', add8['ref_sv'], count=1)
    if wrong_add == add8['ref_sv']:  # reference has no `assign sum =`: break the carry-out instead
        wrong_add = "module adder_8bit(input [7:0] a, b, input cin, output [7:0] sum, output cout);\n assign {cout, sum} = a - b;\nendmodule"
    wrong.append(('rtllm adder_8bit subtracts', score_rtllm(wrong_add, add8['module_name'], add8['testbench'])))
    print(f'References that fail their own testbench here (no candidate can pass these; '
          f'the drivers also report pass@k without them): {bad}')
    broken = [name for name, verdict in wrong if verdict == 'pass']
    for name, verdict in wrong:
        print(f'  wrong candidate "{name}": {verdict}')
    n_vev2 = len(vev2) - sum(t.startswith('Prob') for t, _ in bad)
    n_rtllm = len(rtllm) - sum(not t.startswith('Prob') for t, _ in bad)
    # Counts measured with iverilog 13 on macOS; fewer here means the simulator or setup differs.
    too_few = n_vev2 < 155 or n_rtllm < 47
    if broken:
        print(f'GRADER BUG: wrong candidates passed: {broken}')
    elif too_few:
        print(f'STOP: only {n_vev2}/156 VerilogEval and {n_rtllm}/50 RTLLM references pass (expected 155 and 47). '
              'Check that `iverilog -V` says version 13 before running anything.')
    else:
        print('OK: graders behave as expected')
    return 1 if broken or too_few else 0


if __name__ == '__main__':
    sys.exit(main())
