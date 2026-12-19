"""Run with `python3 tests/test_verified_set.py` (or pytest). Needs iverilog on PATH."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper_repro', 'memory_src'))
from build_memory_dataset import run_tb
from build_verified_set import equivalent, own_tb_evidence

DFF = ("module dff(clk, d, q);\n input clk; input [3:0] d; output reg [3:0] q;\n"
       " always @(posedge clk) q <= d;\nendmodule")
TB_HEAD = ("module tb; reg clk = 0; reg [3:0] d; wire [3:0] q; dff u(.clk(clk), .d(d), .q(q));\n"
           " always #5 clk = ~clk;\n initial begin d = 4'h5; @(posedge clk); #1;\n")
CHECKS = TB_HEAD + ' if (q !== 4\'h5) $fatal(1, "q wrong"); d = 4\'hA; @(posedge clk); #1;\n' \
                   ' if (q !== 4\'hA) $fatal(1, "q wrong"); $finish; end\nendmodule'
PRINTS = TB_HEAD + ' $display("q=%h", q); $finish; end\nendmodule'
CNT = ("module cnt(input clk, input reset, output reg [2:0] q);\n"
       " always @(posedge clk) if (reset) q <= 0; else q <= q + 1;\nendmodule")


def test_fatal_counts_as_failure():
    assert run_tb(DFF.replace('q <= d', 'q <= ~d'), CHECKS) == 'mismatch'


def test_own_tb_needs_a_checking_testbench():
    assert own_tb_evidence(DFF, CHECKS) == 'own_tb'
    assert own_tb_evidence(DFF, PRINTS) == 'weak_tb'


def test_equivalent():
    assert equivalent(CNT, CNT.replace('q + 1', '1 + q'), '')
    assert not equivalent(CNT, CNT.replace('q + 1', 'q + 2'), '')
    assert not equivalent(CNT, CNT.replace('q <= q + 1', 'q <= q'), '')  # stuck at 0: agreement doesn't count


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('ok')
