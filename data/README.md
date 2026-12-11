# Benchmark data (copied in, MIT licensed; each folder keeps its LICENSE)

| Folder | Source | Commit |
|---|---|---|
| `verilog-eval/` | https://github.com/NVlabs/verilog-eval | `c498220d0a52248f8e3fdffe279075215bde2da6` |
| `RTLLM/` | https://github.com/hkust-zhiyao/RTLLM (v2.0) | `51ed553d0ffd32797a1a0a13e051656bf302c81f` |

`verilog-eval/dataset_spec-to-rtl` holds the official VerilogEval v2 testbenches used by
`ChipMATE/paper_repro/official_tb.py`. `ChipMATE/examples/rtllm_v2.jsonl` was built from `RTLLM/`
with `ChipMATE/paper_repro/rtllm/build_rtllm_jsonl.py` and already contains the testbenches,
so `RTLLM/` is only needed to rebuild that file.
