# Runbook: ChipMATE 4B replication on a rented A100

Everything that can be done without a GPU is done and tested on the Mac with a fake model server.
Follow the steps in order. Commands in **Mac** blocks run on your laptop; **GPU** blocks run on the
rented machine.

## Part A: before renting (free)

**A1. Hugging Face access.** The models are gated.
1. Sign in at huggingface.co.
2. Open each page and click the button to request access (approval is automatic):
   - https://huggingface.co/core12345/ChipMATE-V-4B
   - https://huggingface.co/core12345/ChipMATE-P-4B
   - (for later) https://huggingface.co/core12345/ChipMATE-V-9B and https://huggingface.co/core12345/ChipMATE-P-9B
3. Settings → Access Tokens → create a token with **Read** permission. Keep it (it starts with `hf_`).

**A2. Code on GitHub.** Already pushed to branch `v1` of `100NewTon/ChipMATE_v2`. If you change
anything later, `git push` from `~/ChipMATE_v2` before cloning on the GPU machine.
The repo is **private**, so the GPU machine needs a GitHub personal access token to clone it:
GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → access to
`ChipMATE_v2` only, permission "Contents: Read-only". When `git clone` asks, give your GitHub
username and paste the token as the password.

**A3. SSH key** (you do not have one yet). The GPU provider asks for the public key.

Mac:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519      # press Enter for the defaults
cat ~/.ssh/id_ed25519.pub                       # paste this into the provider's SSH key settings
```

## Part B: rent the machine

- **GPU:** 1 × A100 **80 GB** (both 4B agents run on it; the 9B pair also fits later).
- **CPU / RAM / disk:** at least 16 vCPUs, 64 GB RAM, 150 GB disk. The CPU runs every iverilog check.
- **Driver: CUDA 13.0 or newer** (NVIDIA driver 580+). Current vLLM needs it. Most providers let you filter
  the listings by CUDA version; setup.sh checks this first and stops in seconds if the driver is too old.
- **Image:** Ubuntu 22.04 or 24.04 (any plain Ubuntu or "PyTorch" base image; setup.sh installs its own Python).
- On-demand is safest. A cheaper interruptible/spot machine also works, because every run resumes where it stopped, but you will have to restart it by hand.
- Note the hourly price; you pass it to the smoke test.

## Part C: on the GPU machine

**C1. Connect and get the code** (~2 min). Work inside `tmux` so a dropped connection does not stop anything.

GPU:
```bash
ssh -p <PORT> root@<HOST>              # the provider shows this command
tmux new -s chip                        # later: Ctrl-b then d to detach, `tmux attach -t chip` to return
git clone -b v1 https://github.com/100NewTon/ChipMATE_v2.git
cd ChipMATE_v2
```

**C2. Setup** (~20–30 min): driver check, system packages, iverilog 13, Python 3.12 + vLLM, grader check, model download.

GPU:
```bash
export HF_TOKEN=hf_...                  # your token from A1
bash ChipMATE/paper_repro/gpu/setup.sh 4B
```
It must end with `OK: graders behave as expected` and print the versions (saved to `env_versions.txt`).
If it prints `STOP` or `ERROR`, do not continue: copy the output and look at the troubleshooting list below.

**C3. Start the two agents** (~3–5 min).

GPU:
```bash
bash ChipMATE/paper_repro/gpu/start_servers.sh 4B
```
It must end with `Both agents are up`.

**C4. Smoke test** (~5–15 min): 16 problems × 2 samples, then a check and a time/cost estimate.

GPU:
```bash
PRICE_PER_HOUR=<hourly price> bash ChipMATE/paper_repro/gpu/smoke_test.sh 4B
```
Read the `CHECK:` line:
- `looks fine` → go to C5.
- `responses hit the token cap` → `export CHIPMATE_MAX_TOKENS=8192`, run C4 again.
- `generations failed` → look at `logs/vllm_V.log` and `logs/vllm_P.log`.
- Estimate too high for your budget → in `ChipMATE/paper_repro/queue_4b.sh` put `#` in front of runs 7 and 8 (the N × T sweep), or `export N_SAMPLES=5` (the paper uses 10).
- Optional: while it runs, `nvidia-smi` in a second tmux window (Ctrl-b c). If GPU use stays under ~70%, try `export PARALLEL=64` and run C4 again to compare the estimate.

**C5. Full queue.**

GPU:
```bash
bash ChipMATE/paper_repro/queue_4b.sh 2>&1 | tee queue_4b.log
```
Detach with Ctrl-b then d; it keeps running. To check progress at any time:
```bash
tmux attach -t chip
python3 ChipMATE/paper_repro/run_stats.py ChipMATE/paper_repro/runs/4b_paper
```
If anything stops it (server crash, lost machine): `bash ChipMATE/paper_repro/gpu/start_servers.sh stop`,
then C3 again, then the same queue command. Finished samples are kept and skipped.

**C6. Copy results back** after each finished run and at the end. Results live only on the machine.

Mac:
```bash
cd ~/ChipMATE_v2
rsync -avz -e "ssh -p <PORT>" root@<HOST>:ChipMATE_v2/ChipMATE/paper_repro/runs/ ChipMATE/paper_repro/runs/
rsync -avz -e "ssh -p <PORT>" root@<HOST>:'ChipMATE_v2/{env_versions.txt,grader_check.txt,queue_4b.log}' .
```

**C7. Destroy the instance** in the provider's dashboard once everything is copied back. Some
providers keep charging for a stopped machine's disk.

## Temperature and top_k calibration

Finds the decoding settings for the run 18 setup on held-out VeriThoughts problems (design and rules: the top of
`ChipMATE/paper_repro/calibrate.py`). Do C1 to C3 first, then, inside tmux:

GPU:
```bash
gunzip -k data/memory_src/verified_dataset.jsonl.gz
cd ChipMATE/paper_repro && PY=~/venv/bin/python
$PY calibrate.py run timing --price <hourly price> ; $PY calibrate.py report timing   # cost per run, size of round 2
$PY calibrate.py run round1 ; $PY calibrate.py report round1                          # 6 settings x 250 problems
$PY calibrate.py run round2 ; $PY calibrate.py report round2                          # best new one against the current
$PY calibrate.py run final  ; $PY calibrate.py report final                           # VerilogEval, only after a switch
```
Progress at any moment, from any shell: `~/venv/bin/python calibrate.py status`. Each run also rewrites `runs/calib/status.txt`
every minute and adds a line to `runs/calib/progress.jsonl`; every job start and end is in `runs/calib/<round>/<setting>/events.jsonl`.
If a run stops, repeat the same command: finished samples are kept. If P's requests queue while V's cache has room,
restart the servers with e.g. `GPU_UTIL_V=0.40 GPU_UTIL_P=0.52`.

## Later: the 9B pair (same machine or a new one)

GPU:
```bash
bash ChipMATE/paper_repro/gpu/start_servers.sh stop
bash ChipMATE/paper_repro/gpu/setup.sh 9B           # finished steps go fast; this mainly downloads 9B
bash ChipMATE/paper_repro/gpu/start_servers.sh 9B
PRICE_PER_HOUR=<price> bash ChipMATE/paper_repro/gpu/smoke_test.sh 9B
bash ChipMATE/paper_repro/queue_9b.sh 2>&1 | tee queue_9b.log
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Download fails with 401/403 or GatedRepoError | Access not granted for that model or wrong token: redo A1. |
| vLLM log: architecture `Qwen3_5ForConditionalGeneration` not supported | `~/.local/bin/uv pip install --python ~/venv/bin/python -U vllm`; if still unsupported, add `--pre --extra-index-url https://wheels.vllm.ai/nightly` |
| setup.sh: `the driver supports CUDA 12.x` | Destroy the machine and rent one listed with CUDA 13.0+. |
| vLLM log: out of memory at start | `GPU_UTIL=0.40 MAX_MODEL_LEN=12288 bash .../start_servers.sh 4B` |
| vLLM log: error in GDN / linear-attention prefill | `EXTRA_VLLM_ARGS="--gdn-prefill-backend triton" bash .../start_servers.sh 4B` (the authors used this flag) |
| `STOP: only N/156 VerilogEval ... references pass` | `iverilog -V` must say version 13. Re-run setup.sh. |

## What each run measures (queue_4b.sh)

| # | Output folder | What changes | Why |
|---|---|---|---|
| 1 | `runs/4b_paper` | paper settings, reworded specs | main replication number |
| 2 | `runs/4b_vonly` | 1 candidate, 1 turn | Verilog agent alone |
| 3 | `runs/4b_rtllm` | RTLLM v2, all 50 designs | second benchmark |
| 4 | `runs/4b_paper_origspec` | original VerilogEval wording | memorization check |
| 5 | `runs/4b_nobacktrack` | `CHIPMATE_NO_BACKTRACK=1` | keep-only-improvements rule |
| 6 | `runs/4b_n3t1` | 1 turn | best-of-3 without feedback |
| 7–8 | `runs/4b_n5t3`, `runs/4b_n3t5` | more candidates / more turns | N × T sweep |
| 9 | `runs/4b_repo` | the authors' repro settings | do their settings change the number? |
| 10 | `runs/4b_n6t1_vote` | 6 pairs, 1 turn, `CHIPMATE_VOTE=1` | behaviour vote at about the paper's budget |
| 11 | `runs/4b_n6t1_vote_repair` | as 10 + `CHIPMATE_COMPILE_REPAIR=1` | adds compile repair |
| 12 | `runs/4b_paper_vote` | paper settings + vote | vote alone, compared with run 1 |

Every sample is graded twice: `verdict` (the benchmark's own testbench) and `verdict_synth` (the
authors' generated random testbench). Each summary prints pass@k for both.
