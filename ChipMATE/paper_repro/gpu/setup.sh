#!/usr/bin/env bash
# One-time setup on the rented GPU machine (Ubuntu 22.04 or 24.04 with an NVIDIA driver).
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

echo "== 1/6 system packages"
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git tmux curl rsync build-essential autoconf gperf flex bison python3-venv python3-dev >/dev/null

echo "== 2/6 iverilog 12 (VerilogEval supports only version 12)"
if ! iv_version | grep -q 'version 12\.'; then
  if apt-cache policy iverilog | grep -q 'Candidate: 12\.'; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq iverilog >/dev/null
  else
    tmp=$(mktemp -d)
    git clone -q --depth 1 --branch v12_0 https://github.com/steveicarus/iverilog.git "$tmp/iverilog"
    (cd "$tmp/iverilog" && sh autoconf.sh >/dev/null 2>&1 && ./configure -q --prefix=/opt/iverilog12 \
       && make -j"$(nproc)" >/dev/null 2>&1 && $SUDO make install >/dev/null)
    $SUDO ln -sf /opt/iverilog12/bin/iverilog /opt/iverilog12/bin/vvp /usr/local/bin/
    hash -r
  fi
fi
iv_version | grep 'version 12\.' || { echo "ERROR: iverilog 12 is not first on PATH: $(iv_version)"; exit 1; }

echo "== 3/6 python packages: vLLM + chipmate (takes a few minutes)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q -U pip
"$VENV/bin/pip" install -q -U vllm huggingface_hub
"$VENV/bin/pip" install -q -e "$CM"

echo "== 4/6 download models: $SIZES"
for s in $SIZES; do
  for a in V P; do
    HF_TOKEN=$HF_TOKEN "$VENV/bin/python" -c "from huggingface_hub import snapshot_download as d; print(d('core12345/ChipMATE-$a-$s'))" \
      || { echo "ERROR: download of ChipMATE-$a-$s failed. Did you click 'request access' on its Hugging Face page with this account?"; exit 1; }
  done
done

echo "== 5/6 grader check (must end with OK)"
(cd "$CM/paper_repro" && "$VENV/bin/python" check_graders.py) | tee "$ROOT/grader_check.txt"

echo "== 6/6 record versions in env_versions.txt"
{
  date -u
  echo "repo commit: $(git -C "$ROOT" rev-parse HEAD)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "cpus: $(nproc)"
  iv_version
  "$VENV/bin/python" -c "import sys, vllm, torch; print('python', sys.version.split()[0], '| vllm', vllm.__version__, '| torch', torch.__version__)"
} | tee "$ROOT/env_versions.txt"
echo "Setup done. Next: bash ChipMATE/paper_repro/gpu/start_servers.sh $([ "$SIZE" = both ] && echo 4B || echo "$SIZE")"
