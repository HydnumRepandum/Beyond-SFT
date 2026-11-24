#!/bin/bash
# Run once ON THE LOGIN NODE (x86, has internet), from the repo root:
#     bash hpc/curnagl/login_setup.sh
# Light work only (the login node is for transfers): a small x86 venv with huggingface_hub
# and comet_ml, the rclone binary, and the base-model download into the shared cache that
# the GPU jobs read. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source hpc/curnagl/config.env
mkdir -p "$PROJECT_ROOT" "$HF_HOME" "$TOOLS_DIR" "$LOG_DIR" "$RESULTS_BACKUP"

LOGIN_VENV="$PROJECT_ROOT/venv-login-$(uname -m)"
module load "$PYTHON_MODULE" >/dev/null 2>&1 || true
if [[ ! -x "$LOGIN_VENV/bin/python" ]]; then
  python3 -m venv "$LOGIN_VENV"
fi
"$LOGIN_VENV/bin/python" -m pip install -q --upgrade pip
"$LOGIN_VENV/bin/python" -m pip install -q huggingface_hub comet_ml pyyaml pandas numpy
echo "login venv: $LOGIN_VENV"

if ! rclone_bin >/dev/null; then
  arch="$(uname -m)"; zip_arch=amd64; [[ "$arch" == aarch64 ]] && zip_arch=arm64
  mkdir -p "$TOOLS_DIR/rclone-$arch"
  curl -LsSf -o "/tmp/rclone_$$.zip" "https://downloads.rclone.org/rclone-current-linux-$zip_arch.zip"
  "$LOGIN_VENV/bin/python" -c "import zipfile; z=zipfile.ZipFile('/tmp/rclone_$$.zip'); n=[m for m in z.namelist() if m.endswith('/rclone')][0]; open('$TOOLS_DIR/rclone-$arch/rclone','wb').write(z.read(n))"
  chmod +x "$TOOLS_DIR/rclone-$arch/rclone"; rm -f "/tmp/rclone_$$.zip"
fi
RCLONE="$(rclone_bin)"
echo "rclone: $RCLONE"
if "$RCLONE" lsd "$RCLONE_REMOTE:" --max-depth 1 >/dev/null 2>&1; then
  "$RCLONE" mkdir "$RCLONE_REMOTE:$DRIVE_FOLDER"
  echo "Drive OK: $RCLONE_REMOTE:$DRIVE_FOLDER exists."
else
  echo "Drive remote '$RCLONE_REMOTE' is not configured yet. Run:  $RCLONE config"
  echo "  n (new remote) -> name: $RCLONE_REMOTE -> storage: drive -> leave client id/secret empty"
  echo "  -> scope: 1 (full) or 3 (drive.file) -> 'Use web browser to automatically authenticate?' n"
  echo "  -> run the printed 'rclone authorize \"drive\" ...' command on your laptop, paste the token back."
fi

echo "Downloading $BASE_MODEL_ID into $HF_HOME (6-8 GB, skipped if present; MODEL=gemma3 for Gemma 3 12B) ..."
HF_HOME="$HF_HOME" "$LOGIN_VENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$BASE_MODEL_ID'))"

if [[ ! -f "$SECRETS_FILE" ]]; then
  umask 077
  printf '# Comet credentials for the cluster jobs (chmod 600)\nexport COMET_API_KEY=PASTE_YOUR_KEY\n# export COMET_WORKSPACE=your-workspace\n' > "$SECRETS_FILE"
  echo "Created $SECRETS_FILE: put your Comet API key in it (it stays readable only by you)."
fi
echo "Login-node setup done. Next: sbatch --account=\$SLURM_ACCOUNT_NAME hpc/curnagl/setup_env.sbatch (see README)."
