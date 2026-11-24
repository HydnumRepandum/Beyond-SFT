#!/bin/bash
# Copy one task's results and provenance to Google Drive, and upload offline Comet runs.
#     bash hpc/curnagl/sync_results.sh full ds4_task2      (or: smoke ds4_task2)
#     bash hpc/curnagl/sync_results.sh full ds1_task6 ds1_task6__sizes_50-100-250   (a smaller-sizes run)
#     MODEL=gemma3 bash hpc/curnagl/sync_results.sh full ds1_task6 gemma3__ds1_task6   (a Gemma run)
# Runs at the end of each job when the compute node can reach Drive; otherwise run it on the
# login node. `rclone copy` only adds and updates files: nothing is ever deleted on Drive.
#
# Drive layout (one fixed folder, DRIVE_FOLDER in config.env):
#   <DRIVE_FOLDER>/runs_<mode>/<task>/results/      tables (summary, contrasts, log-prob vs generation)
#   <DRIVE_FOLDER>/runs_<mode>/<task>/provenance/   manifests, stage ledger, power logs, footprint
#   <DRIVE_FOLDER>/runs_<mode>/<task>/provenance_<run>/   the same, for a smaller-sizes run
#   <DRIVE_FOLDER>/runs_<mode>/<task>/outputs/      predictions + metadata per run (adapters only with SYNC_ADAPTERS=1)
#   <DRIVE_FOLDER>/runs_<mode>/<model>/<task>/...   the same, for a model other than Llama (MODEL=gemma3)
set -uo pipefail
MODE="${1:?mode: full or smoke}"; TASK="${2:?task key}"; RUN_ID="${3:-$TASK}"
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source hpc/curnagl/config.env
MODE_ROOT="$PROJECT_ROOT/runs_$MODE"
MODEL_DIR=""; [[ "$MODEL" != llama31 ]] && MODEL_DIR="$MODEL/"
DEST="$RCLONE_REMOTE:$DRIVE_FOLDER/runs_$MODE/$MODEL_DIR$TASK"
BASE_RUN="$(model_run_id "$MODEL" "$TASK")"
PROV_DEST="$DEST/provenance"; [[ "$RUN_ID" != "$BASE_RUN" ]] && PROV_DEST="$DEST/provenance_${RUN_ID#"${BASE_RUN}__"}"
STATUS=0

if RCLONE="$(rclone_bin)"; then
  common=(--transfers 4 --tpslimit 8 --exclude '**/checkpoint-*/**' --exclude '**/trainer/**' --exclude '.lock')
  "$RCLONE" copy "$MODE_ROOT/results/$MODEL/$TASK" "$DEST/results" "${common[@]}" || STATUS=1
  "$RCLONE" copy "$MODE_ROOT/provenance/$RUN_ID" "$PROV_DEST" "${common[@]}" --exclude 'comet_offline/**' || STATUS=1
  adapter_rule=(--exclude '**/adapter/**'); [[ "${SYNC_ADAPTERS:-0}" == "1" ]] && adapter_rule=()
  "$RCLONE" copy "$MODE_ROOT/outputs/$MODEL/$TASK" "$DEST/outputs" "${common[@]}" "${adapter_rule[@]}" || STATUS=1
  if [[ $STATUS -eq 0 ]]; then
    echo "$(date -Is) synced from $(hostname)" | "$RCLONE" rcat "$DEST/_last_sync.txt"
    echo "Drive: $DEST is up to date."
  else
    echo "Drive: some copies failed (see rclone messages above)."
  fi
else
  echo "rclone not found: run hpc/curnagl/login_setup.sh on the login node first."; STATUS=1
fi

# Comet runs logged offline on a node without internet.
OFFLINE="$MODE_ROOT/provenance/$RUN_ID/comet_offline"
if compgen -G "$OFFLINE/*.zip" >/dev/null; then
  # shellcheck disable=SC1090
  [[ -f "$SECRETS_FILE" ]] && source "$SECRETS_FILE"
  UPLOADER="$(ls -d "$PROJECT_ROOT"/venv-login-"$(uname -m)" 2>/dev/null)/bin/comet"
  [[ -x "$UPLOADER" ]] || UPLOADER="$(command -v comet || true)"
  if [[ -n "$UPLOADER" && -n "${COMET_API_KEY:-}" ]]; then
    mkdir -p "$OFFLINE/uploaded"
    for archive in "$OFFLINE"/*.zip; do
      if "$UPLOADER" upload "$archive"; then mv "$archive" "$OFFLINE/uploaded/"; else STATUS=1; fi
    done
  else
    echo "Offline Comet runs waiting in $OFFLINE: run this script on the login node (needs the login venv and COMET_API_KEY)."
  fi
fi
exit $STATUS
