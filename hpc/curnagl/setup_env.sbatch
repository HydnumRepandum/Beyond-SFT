#!/bin/bash -l
#SBATCH --job-name=beyond-sft-setup
#SBATCH --partition=gpu-gh
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#
# One-off setup ON A GH200 NODE (aarch64): the login node is x86, so a venv built there
# would not run on the GPU node. Submit from the repo root with hpc/curnagl/submit_setup.sh.
#
# It (1) builds the Python venv, (2) checks what the compute node can reach (internet,
# Hugging Face, Comet, Google Drive through rclone), (3) downloads the base model into the
# shared cache if possible, (4) loads the model on the GPU and runs the unit tests.
# Every check is written to $PROJECT_ROOT/setup_report_<jobid>.txt with OK / FAIL.

set -uo pipefail
REPO_DIR_SUBMIT="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "$REPO_DIR_SUBMIT/hpc/curnagl/config.env"
cd "$REPO_DIR_SUBMIT" || exit 1

REPORT="$PROJECT_ROOT/setup_report_${SLURM_JOB_ID:-local}.txt"
mkdir -p "$PROJECT_ROOT" "$HF_HOME" "$TOOLS_DIR" "$LOG_DIR"
: > "$REPORT"
ok()   { echo "OK    $*" | tee -a "$REPORT"; }
fail() { echo "FAIL  $*" | tee -a "$REPORT"; }
info() { echo "INFO  $*" | tee -a "$REPORT"; }

info "host $(hostname)  arch $(uname -m)  date $(date -Is)"
info "repo $REPO_DIR_SUBMIT  commit $(git rev-parse HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | while read -r l; do info "gpu $l"; done
[[ "$(uname -m)" == "aarch64" ]] && ok "running on aarch64 (GH200 node)" || fail "not aarch64: submit this job to --partition=gpu-gh"

# ---------------------------------------------------------------- connectivity
probe() {  # name url
  if curl -sS -o /dev/null -m 15 -w '%{http_code}' "$2" 2>/dev/null | grep -qE '^(2|3|4)'; then ok "internet: $1 reachable"; return 0; fi
  fail "internet: $1 NOT reachable from the compute node"; return 1
}
probe "pypi.org" "https://pypi.org/simple/pip/"; NET_PYPI=$?
probe "huggingface.co" "https://huggingface.co/api/models/$BASE_MODEL_ID"; NET_HF=$?
probe "comet.com" "https://www.comet.com/api/rest/v2/isAlive/ping"; NET_COMET=$?
probe "googleapis.com (Drive)" "https://www.googleapis.com/discovery/v1/apis"; NET_DRIVE=$?
{
  echo "NET_PYPI=$NET_PYPI"; echo "NET_HF=$NET_HF"; echo "NET_COMET=$NET_COMET"; echo "NET_DRIVE=$NET_DRIVE"
} > "$PROJECT_ROOT/compute_node_network.env"
info "network results saved to $PROJECT_ROOT/compute_node_network.env (read by the task jobs)"

# ---------------------------------------------------------------- python
PY=""
module purge >/dev/null 2>&1 || true
if module load "$PYTHON_MODULE" >/dev/null 2>&1; then
  if python3 -c 'import sys,platform; sys.exit(0 if sys.version_info>=(3,10) and platform.machine()=="aarch64" else 1)'; then
    PY="$(command -v python3)"; ok "python from module $PYTHON_MODULE: $($PY --version)"
  else
    info "module $PYTHON_MODULE gives $(python3 --version 2>&1) on $(python3 -c 'import platform;print(platform.machine())' 2>&1); not usable"
    module purge >/dev/null 2>&1 || true
  fi
fi
if [[ -z "$PY" ]]; then
  if [[ ! -x "$TOOLS_DIR/uv-aarch64/uv" ]]; then
    mkdir -p "$TOOLS_DIR/uv-aarch64"
    curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz \
      | tar -xz -C "$TOOLS_DIR/uv-aarch64" --strip-components=1 || fail "could not download uv"
  fi
  export UV_PYTHON_INSTALL_DIR="$TOOLS_DIR/uv-python"
  "$TOOLS_DIR/uv-aarch64/uv" python install 3.11 && PY="$("$TOOLS_DIR/uv-aarch64/uv" python find 3.11)"
  [[ -n "$PY" ]] && ok "python from uv: $($PY --version)" || { fail "no Python >= 3.10 available"; exit 1; }
fi

# ---------------------------------------------------------------- venv + packages
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PY" -m venv "$VENV_DIR" || { fail "venv creation"; exit 1; }
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install -q --upgrade pip wheel setuptools
# 1. PyTorch with CUDA for aarch64 (PyPI only has CPU wheels for ARM).
python -m pip install -q torch torchvision --index-url "$TORCH_INDEX_URL" \
  && ok "torch $(python -c 'import torch;print(torch.__version__)') installed from $TORCH_INDEX_URL" \
  || { fail "torch install from $TORCH_INDEX_URL"; exit 1; }
# 2. Keep that exact torch build: later installs must not swap it for a CPU wheel.
python - > "$PROJECT_ROOT/torch_constraints.txt" <<'PYEOF'
import torch, torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
PYEOF
export PIP_CONSTRAINT="$PROJECT_ROOT/torch_constraints.txt"
# 3. Unsloth + the project. xformers has no ARM wheels; Unsloth falls back to PyTorch SDPA.
if python -m pip install -q unsloth unsloth_zoo --extra-index-url "$TORCH_INDEX_URL"; then
  ok "unsloth installed with its dependencies"
else
  info "full unsloth install failed (usually xformers on ARM); installing without optional deps"
  python -m pip install -q --no-deps unsloth unsloth_zoo
  python -m pip install -q "bitsandbytes>=0.46" accelerate peft trl datasets sentencepiece protobuf \
    huggingface_hub hf_transfer tyro msgspec cut_cross_entropy torchao triton || true
fi
python -m pip install -q -r requirements.txt --extra-index-url "$TORCH_INDEX_URL" && python -m pip install -q -e . \
  && ok "project requirements installed" || fail "project requirements"
python -m pip install -q nvidia-ml-py pytest && ok "nvidia-ml-py (energy counters) + pytest installed" || fail "nvidia-ml-py"
python -m pip freeze > "$PROJECT_ROOT/pip_freeze_setup_${SLURM_JOB_ID:-local}.txt"
info "pip freeze saved to $PROJECT_ROOT/pip_freeze_setup_${SLURM_JOB_ID:-local}.txt"

# ---------------------------------------------------------------- rclone (Drive)
if ! RCLONE="$(rclone_bin)"; then
  mkdir -p "$TOOLS_DIR/rclone-aarch64"
  curl -LsSf -o /tmp/rclone_$$.zip https://downloads.rclone.org/rclone-current-linux-arm64.zip \
    && python -c "import zipfile,sys; z=zipfile.ZipFile('/tmp/rclone_$$.zip'); n=[m for m in z.namelist() if m.endswith('/rclone')][0]; open('$TOOLS_DIR/rclone-aarch64/rclone','wb').write(z.read(n))" \
    && chmod +x "$TOOLS_DIR/rclone-aarch64/rclone" && rm -f /tmp/rclone_$$.zip
  RCLONE="$(rclone_bin)" || RCLONE=""
fi
if [[ -n "$RCLONE" ]]; then
  ok "rclone available: $RCLONE"
  if "$RCLONE" lsd "$RCLONE_REMOTE:" --max-depth 1 >/dev/null 2>&1; then
    "$RCLONE" mkdir "$RCLONE_REMOTE:$DRIVE_FOLDER" \
      && echo "setup check $(date -Is) from $(hostname)" | "$RCLONE" rcat "$RCLONE_REMOTE:$DRIVE_FOLDER/_setup_check.txt" \
      && ok "Google Drive: wrote $RCLONE_REMOTE:$DRIVE_FOLDER/_setup_check.txt from the compute node" \
      || fail "Google Drive: remote reachable but writing to $DRIVE_FOLDER failed"
  else
    fail "Google Drive: remote '$RCLONE_REMOTE' not configured or not reachable here (run 'rclone config' on the login node, see README); results will be synced from the login node instead"
  fi
else
  fail "rclone not available on the compute node"
fi

# ---------------------------------------------------------------- Comet
if [[ -f "$SECRETS_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$SECRETS_FILE"
fi
if [[ -n "${COMET_API_KEY:-}" ]]; then
  if python - <<'PYEOF'
import os, sys
from comet_ml import API
api = API(api_key=os.environ["COMET_API_KEY"])
workspaces = api.get_workspaces()
print("comet workspaces:", workspaces)
sys.exit(0 if workspaces else 1)
PYEOF
  then ok "Comet API key works from the compute node"; else fail "Comet API not usable from the compute node (runs will log offline)"; fi
else
  fail "COMET_API_KEY not set (put 'export COMET_API_KEY=...' in $SECRETS_FILE, chmod 600)"
fi

# ---------------------------------------------------------------- base model
export HF_HOME
if python -c "from huggingface_hub import snapshot_download as s; s('$BASE_MODEL_ID', local_files_only=True)" >/dev/null 2>&1; then
  ok "base model already in $HF_HOME"
elif [[ $NET_HF -eq 0 ]] && python -c "from huggingface_hub import snapshot_download as s; print(s('$BASE_MODEL_ID'))"; then
  ok "base model downloaded to $HF_HOME"
else
  fail "base model missing; download it on the login node: hpc/curnagl/download_model.sh"
fi

# ---------------------------------------------------------------- GPU smoke tests
export HF_HUB_OFFLINE=1
python - <<'PYEOF' && ok "GPU: torch sees the GH200, bf16 + bitsandbytes 4-bit matmul work" || fail "GPU smoke test (torch / bitsandbytes)"
import torch, bitsandbytes as bnb
assert torch.cuda.is_available(), "CUDA not available"
print(torch.cuda.get_device_name(0), torch.version.cuda, "bf16", torch.cuda.is_bf16_supported())
layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
print("4-bit output", layer(x).shape)
PYEOF
python - <<'PYEOF' && ok "Unsloth loads the 4-bit Llama 3.1 8B and generates" || fail "Unsloth model load / generate"
import os
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained(os.environ["BASE_MODEL_ID"], max_seq_length=1024, load_in_4bit=True, dtype=None)
FastLanguageModel.for_inference(model)
ids = tok("Say OK.", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**ids, max_new_tokens=5)[0]))
PYEOF
PYTHONPATH=src python -m pytest tests -q -x > "$PROJECT_ROOT/pytest_setup.txt" 2>&1 \
  && ok "unit tests pass ($(tail -1 "$PROJECT_ROOT/pytest_setup.txt"))" || fail "unit tests: see $PROJECT_ROOT/pytest_setup.txt"
python -c "from topic_alignment.provenance import gpu_energy_mj; e=gpu_energy_mj(); print(e); assert e" >/dev/null 2>&1 \
  && ok "NVML energy counter readable (per-stage GPU energy will be recorded)" || fail "NVML energy counter not readable (only sampled power will be used)"
bash hpc/curnagl/power_sampler.sh "$PROJECT_ROOT/power_probe.csv" 1 & SAMPLER=$!; sleep 4; kill $SAMPLER 2>/dev/null
grep -q "module_power" "$PROJECT_ROOT/power_probe.csv" \
  && ok "GH200 module power readable (whole-superchip energy will be measured)" \
  || info "module power not exposed; footprint uses GPU energy + CPU/memory estimate"

echo
echo "======== setup summary ========"
cat "$REPORT"
grep -q '^FAIL' "$REPORT" && echo "Some checks failed: read the FAIL lines above before submitting a task." || echo "All checks passed."
