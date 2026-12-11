"""Run with `python3 tests/test_parse_ports.py` (or pytest)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from chipmate.cross_verify import parse_ports


def test_ansi_one_per_line():
    assert parse_ports("module m(input [7:0] a, output reg q);\nendmodule") == ([('a', 8)], [('q', 1)])


def test_several_names_in_one_declaration():
    src = "module m(input [7:0] a, b, input cin, output [7:0] sum, output cout);\nendmodule"
    assert parse_ports(src) == ([('a', 8), ('b', 8), ('cin', 1)], [('sum', 8), ('cout', 1)])


def test_non_ansi_header():
    src = "module m(clk, a, b, p);\n input clk, reset;\n input [7:0] a, b;\n output [15:0] p;\nendmodule"
    assert parse_ports(src) == ([('clk', 1), ('reset', 1), ('a', 8), ('b', 8)], [('p', 16)])


def test_only_first_module():
    src = ("module top(input [3:0] x, output y);\n fa u(.a(x[0]));\nendmodule\n"
           "module fa(input a, output s);\nendmodule")
    assert parse_ports(src) == ([('x', 4)], [('y', 1)])


def test_parameter_widths():
    src = "module m #(parameter W = 8, parameter D = W*2)(input [W-1:0] a, output [D-1:0] y);\nendmodule"
    assert parse_ports(src) == ([('a', 8)], [('y', 16)])


def test_identifiers_containing_keywords_are_not_ports():
    src = "module m(input regA, output wire_out);\n assign data_outputs = regA;\nendmodule"
    assert parse_ports(src) == ([('regA', 1)], [('wire_out', 1)])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('parse_ports tests passed')
