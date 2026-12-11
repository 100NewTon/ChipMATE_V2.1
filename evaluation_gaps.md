# Evaluation gaps in the ChipMATE code

* **Date:** 2026-12-11
* **Scope:** `ChipMATE/chipmate/` (how the two agents check each other while running) and `ChipMATE/paper_repro/` (how the final answers are graded to produce pass@k).
* **Status:** findings from reading the code, plus small checks on the 156 VerilogEval-v2 problems in `ChipMATE/examples/`. Each item says how it was checked.

There are two separate layers, and they fail in different ways:

1. **The grader** (`paper_repro/`): decides whether a final Verilog answer counts as a pass. A gap here makes the published numbers look better or worse than they are.
2. **The agents' own cross-check** (`chipmate/`): decides, at run time, whether the Verilog agent and the Python agent agree and the loop can stop. A gap here makes the system accept wrong designs.

Layer 1 matters most for a replication, because it changes the numbers you are trying to reproduce.

---

## Layer 1: how final answers are graded (`paper_repro/`)

### G1. VerilogEval-v2 and RTLLM are not graded with the benchmarks' own testbenches

`vev2/vev2_framework.py:52` and `rtllm/rtllm_framework.py:52` define `synth_tb()`. It builds a new, generic testbench: it puts the reference module and the candidate side by side, drives both with 200 cycles of random inputs, and counts output differences.

Both benchmarks ship their own testbenches. VerilogEval's `*_test.sv` files contain problem-specific stimulus sequences written by the benchmark authors, and RTLLM ships a `testbench.v` per design. Those hand-written sequences target the cases each problem is about. The generic random testbench does not.

**Why it matters:** the pass rates from these scripts are not comparable to other papers' VerilogEval/RTLLM numbers, which use the official testbenches.

**Checked by:** reading the code. ChipBench (`chipbench/chipbench_framework.py:98`) and CVDP (`cvdp/eval_cvdp_verilog.py`) do load the dataset's testbenches, so this gap applies to VerilogEval and RTLLM only.

### G2. Reset is applied once at the start and never again

In `synth_tb()`, reset is held for two cycles, released, and then left alone for all 200 cycles. Reset ports are in `RESERVED` (`vev2_framework.py:38`) and are skipped when inputs are randomized (line 94).

**Why it matters:** a design whose reset works only at power-up, or whose synchronous reset is wired wrong in the middle of operation, still passes. 48 of the 156 VerilogEval-v2 problems have a reset port.

**Checked by:** reading the code; reset-port count from a script over `examples/verilogeval_v2.jsonl`.

### G3. Inputs wider than 32 bits are not randomized properly

The testbench writes `in = $random;`. `$random` returns a signed 32-bit number. When it is assigned to a wider register, Verilog sign-extends it, so every bit above bit 31 becomes a copy of bit 31. I confirmed this with iverilog on a 100-bit register:

```
0000000000000000012153524
fffffffffffffffffc0895e81
fffffffffffffffff8484d609
```

So in a 100-bit input, bits 32–99 are always all-0 or all-1, never mixed.

**Why it matters:** these 12 VerilogEval-v2 problems have inputs wider than 32 bits and are graded with this weakness: Prob017_mux2to1v, Prob018_mux256to1, Prob021_mux256to1v, Prob023_vector100r, Prob030_popcount255, Prob052_gates100, Prob092_gatesv100, Prob105_rotate100, Prob108_rule90, Prob115_shift18, Prob124_rule110, Prob144_conwaylife. For example, in `mux256to1` all inputs from index 32 to 255 hold the same value, so a mux that picks the wrong bit in that range is not caught. A popcount over 255 bits only ever sees counts near 0–32 or near 223–255.

**Checked by:** script over the problem file, plus an iverilog run.

### G4. Outputs are checked once per cycle, for only 200 cycles

Outputs are compared 1 ns after each rising clock edge. Behavior between edges (asynchronous reset, combinational outputs that change mid-cycle) is not checked. For counters and FSMs, 200 random cycles may never reach deep states, such as a counter wrapping around or a long sequence-detector pattern.

**Checked by:** reading the code. How many problems this affects is not measured.

### G5. Port widths are read with a parser that only handles plain numbers

The `width()` helper inside `synth_tb()` converts `[7:0]` with `int()`. A width written with a parameter, such as `[WIDTH-1:0]`, fails `int()`, and the port is treated as 1 bit wide. Then only the lowest bit is driven and compared.

**Why it matters:** no VerilogEval-v2 problem hits this (checked: 0 cases). RTLLM designs often use parameters, so RTLLM may be affected. **Not checked:** the RTLLM problem file is not in this folder.

### G6. The settings in the scripts differ from the settings the README calls the paper protocol

| Setting | README "paper protocol" | `paper_repro` scripts |
|---|---|---|
| Candidate pairs per turn | 3 | 5 (VEv2, RTLLM, ChipBench), 10 (CVDP) |
| Max turns | 3 | 3, but 5 for CVDP |
| Random vectors per cross-check | 1000 | 30 |
| Temperature | 1.0 | 1.0 for VEv2/RTLLM, but **0.1 by default** for ChipBench (`chipbench_framework.py:35`) |
| Runs per problem for pass@k | 10 | 5 |

The `paper_repro/README.md` says all four benchmarks use "the paper-stated temperature=1.0", but the ChipBench scripts default to 0.1 unless the `TEMPERATURE` environment variable is set.

**Why it matters:** you cannot tell which numbers came from which settings. A replication has to pick one setting and say which one it uses.

**Checked by:** reading the scripts.

### G7. Benchmark inputs and grading were changed for the agent system

- **VerilogEval specs were rewritten** (`vev2/spec_reword.py`): words are swapped for synonyms, and a closing note is added ("Carefully re-read the specification... Pay attention to every port width, reset polarity, and timing requirement"). The script's own comment at line 4 says a first rewording did not remove the model's memorization ("87.4 → 88.5"). This suggests the model has seen VerilogEval during training. The added note is also extra prompting that the baseline models in the table did not get.
- **ChipBench grading got 8 extra hand-written checks** (`chipbench/chipbench_score.py:47`), and a "strict" testbench replaces the dataset's own testbench when one exists (`chipbench_framework.py:98`).

**Why it matters:** if the baselines (GPT, Claude, CodeV-R1 and others) were graded on the original specs and testbenches while ChipMATE was graded on changed ones, the comparison is not like for like. **Not checked:** whether the paper graded baselines the same way. That needs the paper's appendix.

### G8. CVDP: the interface came from earlier model outputs, and some failures are grader failures

- CVDP problems have no reference port list, so `cvdp/extract_cvdp_refsv.py` takes port widths **from candidates generated in an earlier run** and feeds them back as the interface for the next run. The interface the agents work against then comes partly from model output, not only from the spec.
- `cvdp/eval_cvdp_verilog.py:7-9` notes that some CVDP testbenches are written for an older cocotb version and "will show up as FAIL". Those are grader crashes, counted as model failures. This lowers the score, so it works against ChipMATE, but it is still noise.

**Checked by:** reading the code and its comments.

---

## Layer 2: how the agents check each other at run time (`chipmate/`)

These gaps do not change how the final answer is graded. They decide whether the system stops on a wrong answer or picks a worse candidate.

### G9. Agreement is treated as correctness, and the cost of that is never measured

The loop stops as soon as the Verilog and Python outputs match on every test vector (`chipmate/inference.py:207`). Both agents read the same spec. If both misread it the same way (reset polarity, which cycle an output should change on, signed vs unsigned), they agree and the wrong design is returned. The code records `matched`, but nothing measures how often `matched=True` is still wrong under the golden testbench.

### G10. The run-time test inputs have the same weaknesses as the grader

`gen_stimuli()` (`chipmate/cross_verify.py:80`) draws uniform random values and skips reset ports. The testbench applies reset once at the start (line 124) and never again. The default is 30 vectors (`inference.py`), and the paper setting is 1000. Wide inputs are handled correctly here (Python draws the full width), unlike G3.

For combinational problems this is mostly fine: 63 of the 83 combinational VerilogEval-v2 problems have 10 or fewer input bits, so 1000 random vectors cover nearly every input. The weakness is in the 73 sequential problems.

### G11. Missing values on both sides count as a match

From reading `cross_verify.py`: when a Verilog output is unknown (`x`, for example from a register that is never reset), `$display` prints `x`, and the parser regex `(-?\d+)` skips it, so the value is recorded as missing (`None`). When the Python model leaves out a port in its returned dict, that value is also `None`. The comparison `sv_v != py_v` then sees `None == None` and counts it as agreement.

**Why it matters:** a Verilog design that never drives an output and a Python model that forgets the same output "agree". **Not checked by running:** this is from reading the code. Confirm with a small test before writing about it.

### G12. Feedback for sequential designs shows only the failing cycle

`format_v_feedback()` (`chipmate/feedback.py:10`) lists each mismatch with the inputs **on that cycle only**. In a sequential design, the wrong output comes from the inputs on earlier cycles. Without those, the agent is guessing.

### G13. Only n of the n×n possible pairs are compared

Verilog sample *i* is compared only with Python sample *i* (`inference.py:152`). With 3 samples each, that is 3 comparisons out of 9. The other 6 cost only simulation time and would show which samples agree with most of the others.

---

## Which gaps to check first

1. **G1 + G3 + G2 together:** re-grade the same ChipMATE outputs with the official VerilogEval testbenches and compare with the `synth_tb()` grade. If the numbers drop, that is a direct, cheap replication finding. It needs only outputs plus iverilog on the Mac.
2. **G9:** on the same outputs, count how often `matched=True` fails the official testbench.
3. **G6 + G7:** decide which settings your replication uses, and run the original vs reworded VerilogEval specs once each.

All three reuse one set of generated outputs. Only generating those outputs needs a GPU.
