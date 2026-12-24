"""The decision rules of final_stats.py, checked before any final run exists. Run: python3 tests/test_final_stats.py"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper_repro'))
import final_stats as f

HARM, NONE, WORSE = (-13, -22, -4), (-1, -8, 6), (-9, -17, -2)
assert f.memory_verdict(HARM, NONE, WORSE).startswith('MATCH')
assert f.memory_verdict(HARM, HARM, NONE).startswith('ANY CARD')
assert f.memory_verdict(HARM, WORSE, WORSE).startswith('BOTH')
assert f.memory_verdict(HARM, NONE, NONE).startswith('INCONCLUSIVE')
assert f.memory_verdict(NONE, HARM, WORSE).startswith('NOT REPLICATED')
assert f.against_reported(79, 0.7, 75).startswith('ABOVE') and f.against_reported(70, 0.7, 75).startswith('BELOW')
assert f.against_reported(77, 0.7, 75).startswith('NOT') and f.against_reported(79, 3, 75).startswith('NOT')
a, b = f.common([{('p', 0): 1, ('p', 1): 2}, {('p', 1): 3, ('q', 0): 4}])
assert (a, b) == ([2], [3])  # only samples that both arms have
assert f.tokens('a <= b; // x /* y\nc; /* d\n e */ f') == ['a', '<', '=', 'b', ';', 'c', ';', 'f']

assert f.changed_verdict(HARM).startswith('RECALL') and f.changed_verdict(NONE).startswith('NOT SHOWN')
assert f.changed_verdict((9, 2, 17)).startswith('NO DROP')

# The loop cut to n turns: the best pair so far, else the last readable pick, exactly as inference.py returns it.
turn = lambda codes, i, best: {'v_codes': codes, 'best_pair': i, 'best_v_so_far': best}
bad = 'We can not extract the Verilog code in the output.'
r = {'verilog': 'c', 'turn_logs': [turn(['a', bad], 0, ''), turn([bad, bad], 1, ''), turn(['c'], 0, 'c')]}
assert [f.first_turns(r, n)['verilog'] for n in (1, 2, 3, 5)] == ['a', 'a', 'c', 'c'] and len(f.first_turns(r, 2)['turn_logs']) == 2
runs = os.path.join(os.path.dirname(f.HERE), 'paper_repro', 'runs', '4b_b0', 'samples.jsonl')
with open(runs) as saved:
    assert all(f.first_turns(x, 3)['verilog'] == x['verilog'] for x in (json.loads(l) for _, l in zip(range(300), saved)))

# One grader for every benchmark: a changed problem knows its new design from the published one.
t = 'Prob035_count1to10'
_, ref, new = f.twins.tb(t)
top = lambda code: code.replace('RefModule', 'TopModule')
assert [f.grade((f'{t}__twin', top(c))) for c in (new, ref, 'module TopModule(); endmodule')] == ['pass', 'old', 'compile_fail']
assert f.grade((f'{t}__orig', top(ref))) == f.grade((t, top(ref))) == 'pass' and f.grade((f'{t}__orig', top(new))) == 'mismatch'
assert f.grade(('accu', f.RTLLM['accu']['ref_sv'])) == 'pass' and f.grade(('accu', bad)) == 'no_code'
print('ok')
