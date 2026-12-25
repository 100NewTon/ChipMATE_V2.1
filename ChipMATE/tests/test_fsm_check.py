"""Run with `python3 tests/test_fsm_check.py` (or pytest). Needs iverilog; the grading test needs
data/memory_src/verified_dataset.jsonl (gunzip -k the snapshot) and is skipped without it."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper_repro', 'memory_src'))
import fsm_set

FSM = """module det(input clk, input reset, input x, output z);
  localparam A = 2'd0, B = 2'd1, C = 2'd2;
  reg [1:0] state, next;
  always @(*) begin
    case (state)
      A: next = x ? B : A;
      B: begin case (x) 1'b0: next = C; default: next = B; endcase end
      C, 2'd3: next = A;
      default: next = A;
    endcase
  end
  always @(posedge clk) state <= reset ? A : next;
  assign z = state == C;
endmodule"""


def test_is_fsm_and_states():
    assert fsm_set.is_fsm('', FSM)
    assert fsm_set.n_states(FSM) == 4  # A, B, C, 2'd3; labels of the nested case are not counted
    assert fsm_set.is_fsm('Implement a Moore state machine.', 'module m; endmodule')
    assert not fsm_set.is_fsm('Use only combinational logic (no sequential logic or state machines).',
                              'module m(input [1:0] s, output reg y); always @(*) case (s) 0: y = 1; endcase endmodule')


def test_grade_rejects_stuck_answers():
    if not os.path.exists(fsm_set.VERIFIED):
        print('skip: no verified_dataset.jsonl')
        return
    import fsm_check
    from build_verified_set import stuck
    items = fsm_check.load_items()
    for ev in ('own_tb', 'equiv_second', 'benchmark_ref', 'rtllm_tb'):
        it = next((i for i in items if i['evidence'] == ev), None)
        if it is None and ev == 'own_tb':  # VeriCoder only; not in the public repository
            print('skip own_tb: no VeriCoder items')
            continue
        assert fsm_check.grade(it, it['verilog']) == 'pass', it['id']
        bad = stuck(it['verilog'], it['top'], '0')
        assert bad is None or fsm_check.grade(it, bad) != 'pass', it['id']
        assert fsm_check.grade(it, '') == 'no_code'


if __name__ == '__main__':
    test_is_fsm_and_states()
    test_grade_rejects_stuck_answers()
    print('ok')
