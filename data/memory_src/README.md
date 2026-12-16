# Memory-creation dataset

Built by `ChipMATE/paper_repro/memory_src/build_memory_dataset.py` (run with `python3 -I`, needs iverilog).
Evaluation is VerilogEval v2 only; nothing here comes from VerilogEval or HDLBits.

- `memory_dataset.jsonl`: kept items. Fields: `id`, `source`, `tier` (`verified` | `compiles` | `no_reference`), `spec`, `verilog` (reference; null for PyHDL-Eval),
  `test`, `check_kind`, `check` (`pass` = reference passed its own testbench, `compiles` = compile-only),
  `ve_spec_rouge_l` / `ve_spec_nearest`, `ve_code_jaccard` / `ve_code_nearest` (closest VerilogEval problem;
  a spec score of 0.0 means it was below 0.5 and not computed exactly).
- `dropped.jsonl`: dropped items with `drop_reasons`. `report.txt`: counts and the closest items.
- `raw/` (git-ignored, ~450 MB): the downloads. To recreate:
  - `curl -L -o raw/vericoder_rtlcoder/expanded_rtlcoder_10k.jsonl https://huggingface.co/datasets/LLM4Code/expanded_rtlcoder_12k/resolve/main/expanded_rtlcoder_10k.jsonl`
  - `curl -L -o raw/verithoughts/hf_complete_trainset.jsonl https://huggingface.co/datasets/wilyub/VeriThoughtsTrainSet/resolve/main/hf_complete_trainset.jsonl`
  - `git clone --depth 1 https://github.com/zhongkaiyu/ChipBench.git raw/chipbench`
  - `git clone --depth 1 https://github.com/cornell-brg/pyhdl-eval.git raw/pyhdl_eval`
  - RTLLM v2 comes from `ChipMATE/examples/rtllm_v2.jsonl`.

Licenses: VeriThoughts and PyHDL-Eval MIT; ChipBench and RTLLM per their repos; VeriCoder states none (fine for research, unclear for redistribution).

## Committed snapshot

`memory_dataset.jsonl.gz`, `dev.jsonl.gz` and `dropped.jsonl.gz` hold the build from 2026-12-16: port rule plus hand-review decontamination, 30,063 items kept. Decompress with `gunzip -k`. The function-equivalence check (`function_match.py`) was still running at that point, so a few copied K-map or truth-table items may still be in it.
