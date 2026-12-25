"""Run with `PYTHONPATH=. python3 tests/test_repairs.py` from ChipMATE/. Needs iverilog; the extraction test needs
data/memory_src/verified_dataset.jsonl and is skipped without it."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..'), os.path.join(HERE, '..', 'paper_repro', 'memory_src')]
from chipmate.backends import Backend
from chipmate.inference import run_problem
from test_vote import AND, OR, P_AND, REF
import build_repairs as B


class Scripted(Backend):
    """First turn answers `first`; a prompt that carries mismatch feedback gets `fix`."""
    def __init__(self, lang, first, fix):
        self.lang, self.first, self.fix = lang, first, fix

    def generate(self, prompt, n=1, temperature=0.6, max_tokens=4096):
        code = self.fix if 'mismatches' in prompt else self.first
        return [f'```{self.lang}\n{code}\n```'] * n


def test_turn_log_keeps_what_the_agent_saw():
    r = run_problem(task_id='t', question='y = a AND b', ref_sv=REF, v_backend=Scripted('verilog', OR, AND),
                    p_backend=Scripted('python', P_AND, P_AND), n=1, max_turns=2, num_verify_tests=20)
    t0, t1 = r.turn_logs
    assert t0.v_carry_in == '' and t0.v_feedback_in == '' and t0.v_codes[0].strip() == OR
    assert t1.v_carry_in.strip() == OR and t1.v_feedback_in.startswith('Verilog vs Python')
    assert t1.v_codes[0].strip() == AND
    assert t0.p_carry_in == '' and t1.p_carry_in.strip() == P_AND.strip()
    assert t1.p_feedback_in.startswith('Python vs Verilog') and t1.p_codes[0].strip() == P_AND.strip()


def test_error_class():
    assert B.error_class("Your Verilog failed to compile/run:\nd.sv:3: error: 'q' is not a valid l-value") == 'compile:lvalue'
    assert B.error_class('Your Verilog failed to compile/run:\nd.sv:3: syntax error') == 'compile:syntax'
    assert B.error_class('Verilog vs Python: 3/10 mismatches across 10 test vectors.') == 'mismatch'
    assert B.error_class("Your peer's Python failed to execute") is None


def test_record_only_for_a_confirmed_fix():
    import fsm_check
    if not os.path.exists(fsm_check.fsm_set.VERIFIED):
        print('skip: no verified_dataset.jsonl')
        return
    from build_verified_set import stuck
    it, bad = next((i, b) for i in fsm_check.load_items() if i['evidence'] in ('own_tb', 'rtllm_tb')
                   and (b := stuck(i['verilog'], i['top'], '0')))
    fb = "Verilog vs Python: 3/10 mismatches across 10 test vectors.\n  Test 1, signal 'q': got=0, exp=1"
    row = lambda carry, codes: {'id': it['id'], 'source': it['source'], 'turn_logs': [
        {'turn': 0}, {'turn': 1, 'v_carry_in': carry, 'v_feedback_in': fb, 'v_codes': codes}]}
    rec = B.records_from(row(bad, [bad, it['verilog']]), it)
    assert rec and rec['error_class'] == 'mismatch' and rec['fixed'] == it['verilog'] and rec['signals'] == ['q']
    assert B.records_from(row(bad, [bad]), it) is None            # nothing passed: no record
    assert B.records_from(row(it['verilog'], [it['verilog']]), it) is None  # shown code already passed


if __name__ == '__main__':
    test_turn_log_keeps_what_the_agent_saw()
    test_error_class()
    test_record_only_for_a_confirmed_fix()
    print('ok')
