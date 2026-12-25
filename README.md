# ChipMATE 4B: sampling, voting and refinement experiments

Code changes, run logs and graded outputs from experiments with the released
[ChipMATE](https://github.com/zhongkaiyu/ChipMATE) 4B Verilog/Python model pair.

- `ChipMATE/`: the ChipMATE code with our changes (Apache-2.0, see `ChipMATE/LICENSE`). The commit history shows what we changed.
- `ChipMATE/paper_repro/`: run queues, graders and analysis scripts. Results are in `runs/`.
- `data/`: the VerilogEval and RTLLM benchmarks (MIT, licences in their folders) and the memory dataset (sources and
  licences in `data/memory_src/README.md`).
- `data/RUNBOOK.md`: how to repeat the runs on a rented GPU.

This is a cleaned copy of a private repository, so commit IDs differ from the ones recorded in the run logs. Removed from the
whole history: private notes, local folder paths, and the items of the VeriCoder dataset, which states no licence (see
`data/memory_src/README.md`). In `runs/final_evidence` and `runs/changed_loop`, one folder path in the `environment_*.txt` file
was replaced and its line in `MANIFEST.sha256` updated. No other result file covered by those manifests was changed.
