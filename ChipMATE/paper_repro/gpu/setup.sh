#!/usr/bin/env bash
# One-time setup on the rented GPU machine (Ubuntu 22.04 or 24.04, NVIDIA driver with CUDA 13.0+).
# Usage:  HF_TOKEN=hf_xxx bash ChipMATE/paper_repro/gpu/setup.sh [4B|9B|both]
# Safe to re-run: finished steps are skipped or repeated harmlessly.
set -euo pipefail
SIZE=${1:-4B}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)   # repo root: holds ChipMATE/ and data/
CM=$ROOT/ChipMATE
VENV=${VENV:-$HOME/venv}
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
: "${HF_TOKEN:?set HF_TOKEN to your Hugging Face read token (the ChipMATE models are gated)}"
case $SIZE in 4B|9B) SIZES=$SIZE ;; both) SIZES="4B 9B" ;; *) echo "size must be 4B, 9B or both"; exit 1 ;; esac
iv_version() { (iverilog -V 2>&1 || true) | head -1; }
vl_version() { (verilator --version 2>&1 || true) | head -1; }
ver_ge() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" = "$2" ]; }   # is $1 >= $2

echo "== 0/7 GPU driver"
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found: this machine has no NVIDIA driver"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
DRV_CUDA=$( (nvidia-smi || true) | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}' || true)
# Current vLLM wheels ship PyTorch built for CUDA 13.0, which needs driver 580 or newer.
ver_ge "${DRV_CUDA:-0}" 13.0 || { echo "ERROR: the driver supports CUDA ${DRV_CUDA:-unknown}; vLLM needs CUDA 13.0+ (NVIDIA driver 580+). Rent a machine whose listing says CUDA 13.0 or newer."; exit 1; }

echo "== 1/7 system packages"
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git tmux curl rsync ca-certificates build-essential autoconf gperf flex bison \
  help2man perl python3 libfl2 libfl-dev zlib1g-dev >/dev/null

# Graders were validated with iverilog 13: VerilogEval references grade the same on 12 and 13,
# and two RTLLM testbenches need 13 (`break`, whole-array assignment). Ubuntu's apt has 11 or 12.
echo "== 2/7 iverilog 13 (built from source, ~5 min)"
if ! iv_version | grep -q 'version 13\.'; then
  tmp=$(mktemp -d)
  git -c advice.detachedHead=false clone -q --depth 1 --branch v13_0 https://github.com/steveicarus/iverilog.git "$tmp/iverilog"
  (cd "$tmp/iverilog" && sh autoconf.sh >/dev/null 2>&1 && ./configure -q --prefix=/opt/iverilog13 \
     && make -j"$(nproc)" >/dev/null 2>&1 && $SUDO make install >/dev/null)
  $SUDO ln -sf /opt/iverilog13/bin/iverilog /opt/iverilog13/bin/vvp /usr/local/bin/
  hash -r
fi
iv_version | grep 'version 13\.' || { echo "ERROR: iverilog 13 is not first on PATH: $(iv_version)"; exit 1; }

# CHIPMATE_LINT / CHIPMATE_LINT_PICK lint with Verilator. Its warning codes were measured on 5.054;
# Ubuntu's apt has 4.x (22.04, lacks WIDTHTRUNC and others) or 5.020 (24.04), so build the measured version.
echo "== 3/7 Verilator 5.054 (built from source, ~10 min)"
# SKIP_VERILATOR=1 saves the build when no lint arm will run.
if [ -z "${SKIP_VERILATOR:-}" ] && ! vl_version | grep -q '^Verilator 5\.054'; then
  tmp=$(mktemp -d)
  git -c advice.detachedHead=false clone -q --depth 1 --branch v5.054 https://github.com/verilator/verilator.git "$tmp/verilator"
  (cd "$tmp/verilator" && autoconf && ./configure -q --prefix=/usr/local >/dev/null \
     && make -j"$(nproc)" >/dev/null 2>&1 && $SUDO make install >/dev/null)
  hash -r
fi
[ -n "${SKIP_VERILATOR:-}" ] || vl_version | grep '^Verilator 5\.054' || { echo "ERROR: Verilator 5.054 is not first on PATH: $(vl_version)"; exit 1; }

echo "== 4/7 Python 3.12 + vLLM + chipmate (5-10 min)"
# vLLM needs Python 3.11+, and Ubuntu 22.04 has 3.10, so uv provides Python 3.12 here.
command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
"$VENV/bin/python" -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null \
  || { rm -rf "$VENV"; "$UV" venv -q --seed --python 3.12 "$VENV"; }
"$UV" pip install -q --python "$VENV/bin/python" -U "vllm==${VLLM_VERSION:-0.35.0}" huggingface_hub  # the version of every run in the paper
"$UV" pip install -q --python "$VENV/bin/python" -e "$CM"
TORCH_CUDA=$("$VENV/bin/python" -c 'import torch; print(torch.version.cuda)')
ver_ge "$DRV_CUDA" "$TORCH_CUDA" || { echo "ERROR: installed PyTorch needs CUDA $TORCH_CUDA but the driver supports only $DRV_CUDA. Rent a machine with a newer driver."; exit 1; }

echo "== 5/7 grader check (must end with OK)"
(cd "$CM/paper_repro" && "$VENV/bin/python" check_graders.py) | tee "$ROOT/grader_check.txt"

echo "== 6/7 download models: $SIZES"
for s in $SIZES; do
  for a in V P; do
    HF_TOKEN=$HF_TOKEN "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as d; print(d('core12345/ChipMATE-$a-$s'))" \
      || { echo "ERROR: download of ChipMATE-$a-$s failed. Did you click 'request access' on its Hugging Face page with this account?"; exit 1; }
  done
done

echo "== 7/7 record versions in env_versions.txt"
{
  date -u
  echo "repo commit: $(git -C "$ROOT" rev-parse HEAD)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "driver CUDA: $DRV_CUDA | cpus: $(nproc)"
  iv_version
  vl_version
  "$VENV/bin/python" -c "import sys, vllm, torch; print('python', sys.version.split()[0], '| vllm', vllm.__version__, '| torch', torch.__version__, '| torch CUDA', torch.version.cuda)"
} | tee "$ROOT/env_versions.txt"
echo "Setup done. Next: bash ChipMATE/paper_repro/gpu/start_servers.sh $([ "$SIZE" = both ] && echo 4B || echo "$SIZE")"
