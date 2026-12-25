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

## VeriCoder is not in this repository

VeriCoder states no licence, so its items were removed from the `.jsonl.gz` files here, and `dev.jsonl.gz` (VeriCoder only) was
left out. Items that remain: `memory_dataset` 19,163, `verified_dataset` 8,248, `library` 8,160, `dropped` 1,338, `repair_records` 144.
The counts below and in the reports are for the full files, which the runs used.

The memory runs need the full `library.jsonl`; the file used had SHA-256
`1996942f9eb190ae52f666f906da1e3b45e6234299875b3f12cd8de4bc3d45dc`. To rebuild it, download the sources above, then run
`build_memory_dataset.py`, `python3 -m chipmate.memory memory_dataset.jsonl dev.jsonl`, `build_verified_set.py` and `build_library.py`.
We have not checked that a rebuild gives the same hash. Without the full file, `queue_final.sh` and `tests/rehearse_final.py` stop in
the preflight (41 problems get a card instead of 57).

## Committed snapshot

`memory_dataset.jsonl.gz`, `dev.jsonl.gz` and `dropped.jsonl.gz` hold the build from 2026-12-16: port rule plus hand-review decontamination, 30,063 items kept. Decompress with `gunzip -k`. The function-equivalence check (`function_match.py`, results in `function_match.txt`) found no copied K-map, truth-table or waveform circuits. All 3,966 non-symmetric matches were small functions of 2 to 4 inputs, or generic adders and priority encoders, inside unrelated designs.

## Verified subset

`verified_dataset.jsonl` (snapshot `verified_dataset.jsonl.gz`, counts in `verified_report.txt`) holds the 14,825 items whose
reference has independent evidence, built by `ChipMATE/paper_repro/memory_src/build_verified_set.py` (about 12 min on the Mac).
Items keep their fields, with `tier` set to `verified` and an `evidence` field:

- `own_tb` (VeriCoder, 6,577): passes its own testbench, and that testbench rejects a copy whose outputs are stuck at 0 or 1.
  4,039 VeriCoder items marked `verified` above have testbenches that accept such a copy, so they are left out.
- `equiv_second` (VeriThoughts 8,160, ChipBench Ref Model Gen 6): the dataset's spec-only second design matches the reference on
  300 cross-verify vectors with reset pulses, with outputs that change and hold no X.
- `rtllm_tb` (RTLLM v2, 47) and `benchmark_ref` (ChipBench Verilog Gen, 35).

246 are FSMs by spec or code (126 VeriCoder, 111 VeriThoughts, 6 ChipBench, 3 RTLLM). `chipmate.memory.Library` loads the file
as it is and still holds out the dev slice (217 of the 331 dev items are in it). Decontamination is inherited from
`memory_dataset.jsonl`; the three "derive … by inspection … one-hot" VeriCoder items (5242, 8014, 11184) are still in it.
