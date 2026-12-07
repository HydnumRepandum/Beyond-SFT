#!/bin/bash
# Single entry point, run on the login node from the repo root:
#
#   bash hpc/curnagl/submit.sh setup            build the GH200 venv + connectivity/GPU checks (once)
#   bash hpc/curnagl/submit.sh estimate         time / cost / energy estimate for every task
#   bash hpc/curnagl/submit.sh smoke TASK       zero-shot, SFT, SFT->DPO on 50 examples, 1 seed, 1 LR (~20-40 min)
#   bash hpc/curnagl/submit.sh task TASK        the real run: 3 seeds, largest train size
#   bash hpc/curnagl/submit.sh task TASK --sizes "50 100 250"   the same grid on smaller provided
#                                               train files (no zero-shot or generation check: those
#                                               come from the largest-size run)
#   bash hpc/curnagl/submit.sh task TASK --from-base --sizes "50 100 1000"   cold-start check: DPO and KTO
#                                               without SFT, on sizes the main run has finished (also: smoke)
#   bash hpc/curnagl/submit.sh status           your jobs, and which tasks are done
#   bash hpc/curnagl/submit.sh task TASK --model gemma3   the same, with Gemma 3 12B (default: llama31)
#
# Options for smoke/task: --time HH:MM:SS (default: estimate x 1.5), --force (rerun a DONE
# task), --allow-dirty (run with uncommitted code changes; the diff hash is still recorded),
# --sizes "N N ..." (task only: smaller train sizes), --after JOBID (start once that job has ended),
# --model llama31|gemma3 (also for estimate).
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source hpc/curnagl/config.env

ACTION="${1:-}"; shift || true
TASK=""; TIME=""; FORCE=0; ALLOW_DIRTY=0; SIZES=""; AFTER=""; FROM_BASE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --time) TIME="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --sizes) SIZES="$2"; shift 2 ;;
    --from-base) FROM_BASE=1; shift ;;
    --after) AFTER="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    -*) echo "unknown option $1"; exit 2 ;;
    *) TASK="$1"; shift ;;
  esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
model_base_id "$MODEL" >/dev/null || exit 2
BASE_MODEL_ID="$(model_base_id "$MODEL")"; export MODEL BASE_MODEL_ID
CONFIG="configs/${MODEL}_curnagl.yaml"
login_python() {
  local py="$PROJECT_ROOT/venv-login-$(uname -m)/bin/python"
  [[ -x "$py" ]] || die "login venv missing: run  bash hpc/curnagl/login_setup.sh  first"
  echo "$py"
}
[[ "$SLURM_ACCOUNT_NAME" != "CHANGE_ME" ]] || die "set SLURM_ACCOUNT_NAME in hpc/curnagl/config.local.env (copy config.local.env.example)"
mkdir -p "$LOG_DIR"

case "$ACTION" in
  setup)
    sbatch --account="$SLURM_ACCOUNT_NAME" --output="$LOG_DIR/%x-%j.out" hpc/curnagl/setup_env.sbatch
    echo "Follow with: tail -f $LOG_DIR/beyond-sft-setup-<jobid>.out   (report: $PROJECT_ROOT/setup_report_<jobid>.txt)"
    ;;
  estimate)
    PY="$(login_python)"
    "$PY" scripts/estimate_cost.py --all-tasks --config "$CONFIG"
    ;;
  status)
    squeue -u "$USER" -o "%.10i %.30j %.10T %.12M %.12l %.20R" || true
    for mode in smoke full; do
      for prov in "$PROJECT_ROOT/runs_$mode/provenance"/*/; do
        [[ -d "$prov" ]] || continue
        task="$(basename "$prov")"
        state="in progress / stopped"; [[ -f "$prov/DONE" ]] && state="DONE $(cat "$prov/DONE")"
        stages="$(grep '"event": "end"' "$prov/stage_ledger.jsonl" 2>/dev/null | grep '"level": "stage"' | grep -c '"status": "completed"' || true)"
        printf '%-6s %-10s %-40s stages finished: %s\n' "$mode" "$task" "$state" "$stages"
      done
    done
    ;;
  smoke|task)
    [[ -n "$TASK" ]] || die "give a task: ds4_task2, ds1_task6 or ds3_task6"
    if [[ "$MODEL" != llama31 ]]; then
      HF_HOME="$HF_HOME" "$(login_python)" -c "from huggingface_hub import snapshot_download as s; s('$BASE_MODEL_ID', local_files_only=True)" \
        >/dev/null 2>&1 || die "$BASE_MODEL_ID is not in $HF_HOME: run  MODEL=$MODEL bash hpc/curnagl/login_setup.sh  first"
    fi
    train_size_for_task "$TASK" >/dev/null || die "unknown task $TASK"
    MODE=full; [[ "$ACTION" == smoke ]] && MODE=smoke
    BASE_RUN="$(model_run_id "$MODEL" "$TASK")"   # the largest-size run of this model and task
    RUN_ID="$BASE_RUN"
    if [[ -n "$SIZES" ]]; then
      [[ "$MODE" == full ]] || die "--sizes is only for task runs"
      for size in $SIZES; do
        [[ -f "data/raw_or_samples/$(task_samples_dir "$TASK")/$(task_samples_dir "$TASK")_train_set_${size}.csv" ]] \
          || die "no provided train file of size $size for $TASK"
      done
      [[ -f "$PROJECT_ROOT/runs_full/provenance/$BASE_RUN/DONE" || -n "$AFTER" ]] \
        || die "run the largest size first (bash hpc/curnagl/submit.sh task $TASK --model $MODEL), or pass --after its job id"
      RUN_ID="${BASE_RUN}__sizes_${SIZES// /-}"
    fi
    if [[ $FROM_BASE -eq 1 ]]; then
      RUN_ID="${BASE_RUN}__from_base${RUN_ID#"$BASE_RUN"}"
      [[ "$MODE" == smoke ]] && CHECK_SIZES=50 || CHECK_SIZES="${SIZES:-$(train_size_for_task "$TASK")}"
      [[ "$MODE" == smoke ]] && CHECK_SEEDS="${SEEDS%% *}" || CHECK_SEEDS="$SEEDS"
      for size in $CHECK_SIZES; do for seed in $CHECK_SEEDS; do
        cell="$PROJECT_ROOT/runs_$MODE/outputs/$MODEL/$TASK/runs/seed_$seed/train_$size/allocation_shared"
        [[ -f "$cell/preferences/all_wrong.csv" || -n "$AFTER" ]] \
          || die "the main run has not finished $MODEL $TASK size $size seed $seed yet: wait for it, or pass --after its job id"
      done; done
    fi
    JOB_NAME="bsft-$MODE-$RUN_ID"
    PROV_DIR="$PROJECT_ROOT/runs_$MODE/provenance/$RUN_ID"

    [[ -x "$VENV_DIR/bin/python" ]] || die "GH200 venv missing: run  bash hpc/curnagl/submit.sh setup  first"
    ls "$PROJECT_ROOT"/setup_report_*.txt >/dev/null 2>&1 || die "no setup report: run  bash hpc/curnagl/submit.sh setup  first"
    REPORT="$(ls -t "$PROJECT_ROOT"/setup_report_*.txt | head -1)"
    if grep -qE '^FAIL +(GPU|Unsloth|unit tests|base model|not aarch64)' "$REPORT"; then
      grep '^FAIL' "$REPORT"; die "the last setup ($REPORT) has blocking failures"
    fi
    grep '^FAIL' "$REPORT" | sed 's/^/note (non-blocking): /' || true
    if [[ -f "$PROV_DIR/DONE" && $FORCE -eq 0 ]]; then
      die "$TASK ($MODE) already finished on $(cat "$PROV_DIR/DONE"). Use --force to run it again."
    fi
    if squeue -h -u "$USER" -n "$JOB_NAME" -o %i | grep -q .; then
      die "a job named $JOB_NAME is already queued or running: $(squeue -h -u "$USER" -n "$JOB_NAME" -o '%i %T')"
    fi
    if [[ -n "$(git status --porcelain --untracked-files=no)" && $ALLOW_DIRTY -eq 0 ]]; then
      git status --short --untracked-files=no
      die "uncommitted code changes: commit them first so the manifest's git commit is the code that ran (or --allow-dirty)"
    fi
    if [[ "$MODE" == "full" && -z "$SIZES" && $FROM_BASE -eq 0 && ! -f "$PROJECT_ROOT/runs_smoke/provenance/$BASE_RUN/DONE" \
          && ! -f "$PROJECT_ROOT/runs_smoke/provenance/$(model_run_id "$MODEL" ds4_task2)/DONE" ]]; then
      echo "note: no $MODEL smoke run has finished yet. Recommended first:  bash hpc/curnagl/submit.sh smoke $TASK --model $MODEL"
      read -r -p "Submit the full run anyway? [y/N] " answer; [[ "$answer" == [yY] ]] || exit 0
    fi
    if [[ -z "$TIME" ]]; then
      if [[ "$MODE" == smoke ]]; then TIME="02:00:00"
      else
        PY="$(login_python)"
        CAL=()
        FIRST_TASK_RUN="$(model_run_id "$MODEL" ds4_task2)"
        if [[ ( -n "$SIZES" || $FROM_BASE -eq 1 ) && -f "$PROJECT_ROOT/runs_full/provenance/$BASE_RUN/DONE" ]]; then
          CAL=(--calibrate "$PROJECT_ROOT/runs_full/provenance/$BASE_RUN")   # same model and task, largest size
        elif [[ -f "$PROJECT_ROOT/runs_full/provenance/$FIRST_TASK_RUN/DONE" && "$TASK" != ds4_task2 ]]; then
          CAL=(--calibrate "$PROJECT_ROOT/runs_full/provenance/$FIRST_TASK_RUN")
        elif [[ "$MODEL" != llama31 && -f "$PROJECT_ROOT/runs_full/provenance/$TASK/DONE" ]]; then
          # No run of this model yet: the Llama run of the same task, scaled by model size.
          CAL=(--calibrate "$PROJECT_ROOT/runs_full/provenance/$TASK" --calibration-config configs/llama31_curnagl.yaml)
        fi
        SIZE_ARGS=(); [[ -n "$SIZES" ]] && SIZE_ARGS=(--train-size $SIZES --added-sizes)
        [[ $FROM_BASE -eq 1 ]] && SIZE_ARGS+=(--from-base --learning-rates "$(wc -w <<< "$FROM_BASE_LEARNING_RATES" | tr -d ' ')")
        TIME="$("$PY" scripts/estimate_cost.py --config "$CONFIG" --task "$TASK" "${SIZE_ARGS[@]}" --print-walltime "${CAL[@]}")"
        "$PY" scripts/estimate_cost.py --config "$CONFIG" --task "$TASK" "${SIZE_ARGS[@]}" --quiet "${CAL[@]}"
      fi
    fi
    mkdir -p "$PROV_DIR"
    DEPENDENCY=(); [[ -n "$AFTER" ]] && DEPENDENCY=(--dependency="afterany:$AFTER")
    JOB_ID="$(sbatch --parsable --account="$SLURM_ACCOUNT_NAME" --job-name="$JOB_NAME" --time="$TIME" \
      "${DEPENDENCY[@]}" --output="$LOG_DIR/%x-%j.out" \
      --export=ALL,TASK_KEY="$TASK",MODEL="$MODEL",RUN_MODE="$MODE",FORCE="$FORCE",RUN_ID="$RUN_ID",TRAIN_SIZES="$SIZES",FROM_BASE="$FROM_BASE" \
      hpc/curnagl/run_task.sbatch)"
    printf '%s\tjob=%s\tmodel=%s\ttask=%s\tmode=%s\tsizes=%s\tafter=%s\ttime=%s\tcommit=%s\tuser=%s\n' "$(date -Is)" "$JOB_ID" "$MODEL" "$TASK" "$MODE" \
      "${SIZES:-largest}" "${AFTER:-none}" "$TIME" "$(git rev-parse HEAD)" "$USER" >> "$PROV_DIR/submissions.tsv"
    echo "Submitted $JOB_NAME as job $JOB_ID (walltime $TIME$([[ -n "$AFTER" ]] && echo ", starts after job $AFTER"))."
    echo "  log      : $LOG_DIR/$JOB_NAME-$JOB_ID.out"
    echo "  records  : $PROV_DIR"
    echo "  Comet    : project $(comet_project "$MODEL" "$TASK" "$MODE")   (python scripts/comet_status.py --task $TASK)"
    ;;
  *)
    sed -n '2,15p' "$0"; exit 2 ;;
esac
