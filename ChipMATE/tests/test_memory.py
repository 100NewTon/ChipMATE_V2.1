import json
import subprocess

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chipmate import memory, prompts


def test_memory_off_prompts_unchanged():
    old = {}
    exec(subprocess.check_output(["git", "show", "HEAD:ChipMATE/chipmate/prompts.py"], text=True), old)
    for turn, hist, err in [(0, [], ""), (1, ["module m; endmodule"], "x" * 2500)]:
        assert prompts.build_v_prompt("Q", turn, hist, err) == old["build_v_prompt"]("Q", turn, hist, err)
        assert prompts.build_p_prompt("Q", turn, hist, err) == old["build_p_prompt"]("Q", turn, hist, err)


def test_neutral_keeps_length():
    plain = prompts.build_v_prompt("Q", 1, ["c"], "e" * 3000)
    neutral = prompts.build_v_prompt("Q", 1, ["c"], "e" * 3000, memory="m" * 500, neutral=True)
    assert len(neutral) == len(plain)


def test_sanitize_renames_and_caps():
    s = memory.sanitize("module foo(a); foo_x u(); // foo\nendmodule", 1000)
    assert "module Example(a)" in s and "foo_x" in s and "// Example" in s
    assert len(memory.sanitize("module m;" + "x" * 50, 20)) < 50


def test_library_abstains_and_holds_out_dev(tmp_path):
    items = [{"id": f"vericoder_rtlcoder/{i}", "source": "vericoder_rtlcoder", "tier": "verified",
              "spec": f"shift register lfsr taps {i}", "verilog": "module lf(); endmodule"} for i in range(200)]
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in items))
    lib = memory.Library(str(p))
    assert 0 < len(lib.items) < 200 and not any(memory.is_dev(x) for x in lib.items)
    assert "module Example" in lib.block("lfsr shift register", min_score=0)
    assert lib.block("lfsr shift register", min_score=1e9) == ""
    assert lib.block("zzz unrelated", min_score=0) == ""
