"""Does the 31B recall VerilogEval, or read the spec? Each twin changes a rule in the spec and the same rule in the reference.
A model that repeats the published design fails the twin; one that reads the spec passes both.

python3 twins.py build                       checks every twin, writes twin_prompts.jsonl (original + twin per problem)
python3 ask.py twin_prompts.jsonl out/twins_31b.jsonl --model gemma-4-31b-it --n 4 --max-rupees 30
python3 twins.py score out/twins_31b.jsonl
The 4B pair gets the same problems through queue_final.sh, which calls pipeline().

Problems were picked from those the 31B solved 2/2, so the originals are answered again: comparing with the old 2/2 would be unfair.
"""
import collections, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from score import HERE, boot, categories, extract_verilog
from compare_runs import T
from official_tb import score_vev2

TWINS = {  # task: (spec edits, reference edits); whitespace in the old text matches any whitespace
 'Prob035_count1to10': ([('1 through 10', '3 through 12'), ('the counter to 1.', 'the counter to 3.')], [('q == 10', 'q == 12'), ('q <= 1;', 'q <= 3;')]),
 'Prob046_dff8p': ([('0x34', '0xC7'), ('negative edge', 'positive edge')], [("8'h34", "8'hC7"), ('negedge clk', 'posedge clk')]),
 'Prob056_ece241_2013_q7': ([('0 | 0 | Qold', '0 | 0 | ~Qold'), ('1 | 1 | ~Qold', '1 | 1 | Qold')], [('j&~Q | ~k&Q', '~j&~k&~Q | j&~k | j&k&Q')]),
 'Prob067_countslow': ([('a decade counter', 'a counter'), ('0 through 9, inclusive, with a period of 10', '0 through 11, inclusive, with a period of 12')], [('q == 9', 'q == 11')]),
 'Prob074_ece241_2014_q4': ([('NOR gate', 'NAND gate')], [('~|s', '~&s')]),
 'Prob075_counter_2bc': ([("weakly not-taken (2'b01)", "strongly taken (2'b11)")], [('state <= 1;', 'state <= 3;')]),
 'Prob079_fsm3onehot': ([('B | C, B | 0', 'B | C, D | 0'), ('C | A, D | 0', 'C | D, A | 1'), ('D | C, B | 1', 'D | A, B | 0')],
   [('(state[A] | state[C]) & ~in', '(state[A] | state[D]) & ~in | state[C] & in'), ('(state[A] | state[B] | state[D]) & in', '(state[A] | state[D]) & in'),
    ('(state[B] | state[D]) & ~in', 'state[B] & ~in'), ('= state[C] & in;', '= state[B] & in | state[C] & ~in;'), ('out = (state[D])', 'out = (state[C])')]),
 'Prob082_lfsr32': ([('32, 22, 2, and 1', '32, 25, 7, and 3')], [('q_next[21]', 'q_next[24]'), ('q_next[1]', 'q_next[6]'), ('q_next[0]', 'q_next[2]')]),
 'Prob084_ece241_2013_q12': ([('000, Z=Q[0], when ABC is 001, Z=Q[1]', '000, Z=Q[7], when ABC is 001, Z=Q[6]')], [('q[ {A, B, C} ]', 'q[ ~{A, B, C} ]')]),
 'Prob085_shift4': ([('the load input has higher priority', 'the ena input has higher priority')], [('else if (load)', 'else if (load && !ena)')]),
 'Prob086_lfsr5': ([('positions 5 and 3', 'positions 5 and 2')], [('q_next[2]', 'q_next[1]')]),
 'Prob088_ece241_2014_q5b': ([("machine which is an implementation of the 2's complementer.", 'machine.'), ('B --x=1 (z=0)--> B', 'B --x=1 (z=0)--> A')], [('B: state <= B;', 'B: state <= x ? A : B;')]),
 'Prob091_2012_q2b': ([('C (0) --1--> E', 'C (0) --1--> B'), ('E (1) --0--> D', 'E (1) --0--> B')], [('y[0]&w', '(y[0]|y[2])&w | y[4]&~w'), ('y[1]|y[2]|y[4]|y[5]', 'y[1]|y[2]|y[5]')]),
 'Prob096_review2015_fsmseq': ([('sequence 1101', 'sequence 1011')], [('data ? S11: S;', 'data ? S1 : S11;'), ('data ? S11 : S110;', 'data ? S110 : S;'), ('data ? Done : S;', 'data ? Done : S11;')]),
 'Prob105_rotate100': ([("2'b01 rotates right", "2'b01 rotates left"), ("2'b10 rotates left", "2'b10 rotates right")], [("ena == 2'h1", "ena == 2'b10"), ("ena == 2'h2", "ena == 2'b01")]),
 'Prob107_fsm1s': ([('reset state is B', 'reset state is A'), ('A (out=0) --in=0--> B', 'A (out=0) --in=0--> A'), ('A (out=0) --in=1--> A', 'A (out=0) --in=1--> B')], [('in ? A : B', 'in ? B : A '), ('state <= B;', 'state <= A;')]),
 'Prob108_rule90': ([('Rule 90', 'Rule 165'), ('the XOR of', 'the XNOR of')] + [(f'{a} | {b} | {c} | {a ^ c}', f'{a} | {b} | {c} | {1 - (a ^ c)}') for a in (0, 1) for b in (0, 1) for c in (0, 1)],
   [("q[$bits(q)-1:1] ^ {q[$bits(q)-2:0], 1'b0}", "~(q[$bits(q)-1:1] ^ {q[$bits(q)-2:0], 1'b0})")]),
 'Prob110_fsm2': ([('to state OFF', 'to state ON'), ('--k=0--> ON', '--k=0--> OFF'), ('--k=1--> OFF', '--k=1--> ON')], [('k ? A : B', 'k ? B : A'), ('state <= A;', 'state <= B;')]),
 'Prob115_shift18': ([("2'b00: shift left by 1 bit", "2'b00: shift right by 8 bits"), ("2'b01: shift left by 8 bits", "2'b01: shift right by 1 bit"), ("2'b10: shift right by 1 bit", "2'b10: shift left by 8 bits"), ("2'b11: shift right by 8 bits", "2'b11: shift left by 1 bit")],
   [("2'b00: q <= {q[62", "2'b11: q <= {q[62"), ("2'b01: q <= {q[55", "2'b10: q <= {q[55"), ("2'b10: q <= {q[63], q", "2'b01: q <= {q[63], q"), ("2'b11: q <= {{8", "2'b00: q <= {{8")]),
 'Prob119_fsm3': ([('B | C, B | 0', 'B | C, D | 0'), ('C | A, D | 0', 'C | D, A | 1'), ('D | C, B | 1', 'D | A, B | 0')],
   [('B: next = in ? B : C;', 'B: next = in ? D : C;'), ('C: next = in ? D : A;', 'C: next = in ? A : D;'), ('D: next = in ? B : C;', 'D: next = in ? B : A;'), ('state==D', 'state==C')]),
 'Prob121_2014_q3bfsm': ([('001 | 001, 100 | 0', '001 | 011, 100 | 0'), ('010 | 010, 001 | 0', '010 | 010, 001 | 1'), ('100 | 011, 100 | 1', '100 | 010, 000 | 0')], [('x ? E : B', 'x ? E : D'), ('x ? E : D;\n      default', 'x ? A : C;\n      default'), ('state == E', 'state == C')]),
 'Prob124_rule110': ([('Rule 110', 'Rule 124'), ('1 | 0 | 0 | 0', '1 | 0 | 0 | 1'), ('0 | 0 | 1 | 1', '0 | 0 | 1 | 0')],
   [("(q[$bits(q)-1:1] & ~q[$bits(q)-1:0] & ~{q[$bits(q)-2:0], 1'b0})", "(~q[$bits(q)-1:1] & ~q[$bits(q)-1:0] & {q[$bits(q)-2:0], 1'b0})")]),
 'Prob127_lemmings1': ([('the same time, it will still switch directions', 'the same time, it will keep walking in the same direction'), ('machine to walk left', 'machine to walk right')],
   [('bump_left ? WR', '(bump_left & ~bump_right) ? WR'), ('bump_right ? WL', '(bump_right & ~bump_left) ? WL'), ('state <= WL', 'state <= WR')]),
 'Prob128_fsm_ps2': ([('three bytes long', 'four bytes long'), ('each three byte message', 'each four byte message'), ('in[3]', 'in[5]'), ('other two bytes', 'other three bytes'), ('all 3 bytes', 'all 4 bytes'), ('third byte', 'fourth byte')],
   [('in[3]', 'in[5]'), ('reg [1:0] state', 'reg [2:0] state'), ('reg [1:0] next', 'reg [2:0] next'), ('DONE=3', 'DONE=3, BYTE4=4'), ('BYTE3: next = DONE;', 'BYTE3: next = BYTE4; BYTE4: next = DONE;')]),
 'Prob129_ece241_2013_q8': ([('"101"', '"110"')], [('x ? S1 : S10', 'x ? S10 : S'), ('S10: next = x ? S1 : S', 'S10: next = x ? S10 : S'), ('S10: z = x', 'S10: z = ~x')]),
 'Prob138_2012_q2fsm': ([('D (0) --0--> A', 'D (0) --0--> C'), ('E (1) --0--> D', 'E (1) --0--> B'), ('F (1)', 'F (0)')], [('w ? F : A', 'w ? F : C'), ('E: next = w ? E : D', 'E: next = w ? E : B'), ('(state == E) || (state == F)', '(state == E)')]),
 'Prob140_fsm_hdlc': ([('exactly 6 consecutive 1s (i.e., 01111110)', 'exactly 5 consecutive 1s (i.e., 0111110)'), ('every 5 consecutive', 'every 4 consecutive'), ('7 or more consecutive', '6 or more consecutive'),
    ('(1) 0111110:', '(1) 011110:'), ('(2) 01111110:', '(2) 0111110:'), ('(3) 01111111...: Error (7 or', '(3) 0111111...: Error (6 or')], [('in ? S5 : S0', 'in ? S5 : SDISC'), ('in ? S6 : SDISC', 'in ? SERR : SFLAG')]),
 'Prob141_count_clock': ([('12:00 AM', '6:30 PM')], [("25'h0120000", "25'h1063000")]),
 'Prob142_lemmings2': ([('in the same direction as before the fall', 'in the opposite direction to the one before the fall')], [('ground ? WL : FALLL', 'ground ? WR : FALLL'), ('ground ? WR : FALLR', 'ground ? WL : FALLR')]),
 'Prob143_fsm_onehot': ([('S5 (0, 0) --0--> S8', 'S5 (0, 0) --0--> S9'), ('S6 (0, 0) --0--> S9', 'S6 (0, 0) --0--> S8'), ('S7 (0, 1) --1--> S7', 'S7 (0, 1) --1--> S1')],
   [('(state[0] | state[8]', '(state[0] | state[7] | state[8]'), ('(state[6] | state[7])', 'state[6]'), ('next_state[8] = !in && state[5]', 'next_state[8] = !in && state[6]'), ('next_state[9] = !in && state[6]', 'next_state[9] = !in && state[5]')]),
 'Prob144_conwaylife': ([('2 neighbours: Cell state does not change', '2 neighbours: Cell becomes 1'), ('3 neighbours: Cell becomes 1', '3 neighbours: Cell state does not change')], [("& 3'h7 | q[i*16+j]) == 3'h3", "& {2'b11, ~q[i*16+j]}) == 3'h2")]),
 'Prob150_review2015_fsmonehot': ([('S1 () --d=0--> S', 'S1 () --d=0--> S1'), ('--ack=1--> S', '--ack=1--> S1')], [(' | state[S1]&~d', ''), (' | state[Wait]&ack', ''), ('S1_next = state[S]&d', 'S1_next = state[S]&d | state[S1]&~d | state[Wait]&ack')]),
}


def edit(text, edits, t):
    for old, new in edits:
        text, n = re.subn(r'\s+'.join(map(re.escape, old.split())), lambda _: new, text)
        assert n, (t, old)
    return text


def tb(t):
    ref = open(f'{T}/{t}_ref.sv').read()
    return open(f'{T}/{t}_test.sv').read(), ref, edit(ref, TWINS[t][1], t)


def grade(a):
    """(verdict against the original, verdict against the twin)"""
    t, code = a
    test, ref, twin = tb(t)
    return score_vev2(code, test, ref), score_vev2(code, test, twin)


def build():
    specs = {r['id']: r['prompt'] for r in map(json.loads, open(f'{HERE}/solo_prompts.jsonl'))}
    old = {r['task_id']: r['verilog'] for r in map(json.loads, open(f'{HERE}/out/solo_31b_graded.jsonl'))}
    jobs = [(t, c) for t in TWINS for c in (old[t], tb(t)[2].replace('RefModule', 'TopModule'))]
    with ProcessPoolExecutor() as pool:
        got = list(pool.map(grade, jobs))
    bad = [(t, got[2 * i], got[2 * i + 1]) for i, t in enumerate(TWINS) if (got[2 * i], got[2 * i + 1]) != (('pass', 'mismatch'), ('mismatch', 'pass'))]
    assert not bad, bad  # the testbench must tell the old design and the new one apart, both ways
    with open(f'{HERE}/twin_prompts.jsonl', 'w') as f:
        for t in TWINS:
            for kind, p in (('orig', specs[t]), ('twin', edit(specs[t], TWINS[t][0], t))):
                f.write(json.dumps({'id': f'{t}|{kind}', 'prompt': p}) + '\n')
    print(len(TWINS), 'twins; the testbench separates old and new design in all of them;', dict(collections.Counter(categories()[t] for t in TWINS)))


def pipeline(specs, out, n=None):
    """The problems of `specs`, unchanged (__orig) and changed (__twin), as vev2_framework.py reads them:
    OUT/changed.jsonl, and OUT/changed_tests for VEV2_TESTS."""
    q, tests, tasks = {p['task_id']: p['question'] for p in map(json.loads, open(specs))}, f'{out}/changed_tests', list(TWINS)[:n]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(grade, [(t, design.replace('RefModule', 'TopModule')) for t in tasks for design in tb(t)[1:]]))
    assert got == [('pass', 'mismatch'), ('mismatch', 'pass')] * len(tasks), got
    os.makedirs(tests, exist_ok=True)
    with open(f'{out}/changed.jsonl', 'w') as f:
        for t in tasks:
            test, ref, twin = tb(t)
            for kind, spec, design in (('orig', q[t], ref), ('twin', edit(q[t], TWINS[t][0], t), twin)):
                for end, text in (('test', test), ('ref', design)):
                    with open(f'{tests}/{t}__{kind}_{end}.sv', 'w') as g:
                        g.write(text)
                f.write(json.dumps({'task_id': f'{t}__{kind}', 'question': spec, 'ref_sv': design}) + '\n')
    return 2 * len(tasks)


def score(path):
    rows = [json.loads(l) for l in open(path)]
    with ProcessPoolExecutor() as pool:
        got = list(pool.map(grade, [(r['id'].split('|')[0], extract_verilog(r['text'])) for r in rows]))
    ok, old = {'orig': collections.defaultdict(list), 'twin': collections.defaultdict(list)}, collections.Counter()
    for r, (vo, vt) in zip(rows, got):
        t, kind = r['id'].split('|')
        ok[kind][t].append((vo if kind == 'orig' else vt) == 'pass')
        if kind == 'twin' and vt != 'pass':
            old[t, 'OLD DESIGN' if vo == 'pass' else vt] += 1
    p = {k: {t: sum(v) / len(v) for t, v in d.items()} for k, d in ok.items()}
    ids = sorted(set(p['orig']) & set(p['twin']))
    m, lo, hi = boot(p['orig'], p['twin'], ids)
    print(f'{len(rows)} answers, {len(ids)} problems, cut {sum(r["finish"] == "length" for r in rows)}')
    print(f'original {100 * sum(p["orig"][t] for t in ids) / len(ids):.1f}  twin {100 * sum(p["twin"][t] for t in ids) / len(ids):.1f}  difference {m:+.1f} ({lo:+.1f} .. {hi:+.1f})')
    print('failed twin answers:', dict(old) or 'none')
    print('failed originals:', {t: v.count(False) for t, v in ok['orig'].items() if not all(v)} or 'none')


if __name__ == '__main__':
    build() if sys.argv[1] == 'build' else score(sys.argv[2])
