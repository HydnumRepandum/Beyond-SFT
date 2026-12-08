#!/bin/bash -l
#SBATCH --job-name=beyond-sft
#SBATCH --partition=gpu-gh
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#
# One task, one job. Submit with hpc/curnagl/submit_task.sh TASK (never sbatch directly):
# it checks the task is not already done or running and sets the walltime from the estimate.
#
# Checkpoints, at three levels:
#   * every finished stage (SFT, each DPO/KTO/continued-SFT run, each
#     generation run) is kept and skipped on the next start;
#   * inside a stage the trainer saves a checkpoint every 25 optimizer steps and resumes it;
#   * 15 minutes before the time limit Slurm sends USR1: the job stops the current stage,
#     writes its records, syncs, and requeues itself (at most MAX_REQUEUES times).
#
# Provenance (for reproducibility and footprint), in $PROJECT_ROOT/runs_<mode>/provenance/<run id>/
# (<task> for Llama, gemma3__<task> for Gemma; __sizes_... for smaller train sizes):
#   attempt_<job>_r<restart>/manifest_start.json  machine, GPU, driver, packages, git commit, Slurm allocation, start time
#   attempt_<job>_r<restart>/manifest_end.json    end time, status, duration, GPU energy, sampled power
#   attempt_<job>_r<restart>/power.csv            GPU (+ GH200 module) power every 5 s
#   attempt_<job>_r<restart>/pip_freeze.txt, nvidia_smi_q.txt, sacct.txt, job.log
#   stage_ledger.jsonl                            start/stop/GPU energy of every stage
#   attempts.jsonl, footprint.json, footprint.md  totals across attempts
#   DONE                                          written when the task finished

set -uo pipefail
TASK="${TASK_KEY:?TASK_KEY is set by submit_task.sh}"
MODE="${RUN_MODE:-full}"            # full | smoke
MODEL="${MODEL:-llama31}"           # llama31 | gemma3: configs/<MODEL>_curnagl.yaml, outputs/<MODEL>
RUN_ID="${RUN_ID:-$TASK}"           # [<model>__]TASK[__sizes_50-100-250], set by submit.sh
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "$SUBMIT_DIR/hpc/curnagl/config.env"
cd "$SUBMIT_DIR" || exit 1

RESTART="${SLURM_RESTART_COUNT:-0}"
MODE_ROOT="$PROJECT_ROOT/runs_$MODE"
PROV_DIR="$MODE_ROOT/provenance/$RUN_ID"
ATTEMPT_DIR="$PROV_DIR/attempt_${SLURM_JOB_ID}_r${RESTART}"
mkdir -p "$ATTEMPT_DIR" "$RESULTS_BACKUP"
MODEL_CONFIG="configs/${MODEL}_curnagl.yaml"
[[ -f "$MODEL_CONFIG" ]] || { echo "no config $MODEL_CONFIG for model $MODEL"; exit 1; }
echo "=== $(date -Is) model=$MODEL task=$TASK run=$RUN_ID mode=$MODE job=$SLURM_JOB_ID restart=$RESTART node=$(hostname) ==="

# ------------------------------------------------------------------ one job per task
exec 9>"$PROV_DIR/.lock"
if ! flock -n 9; then
  echo "Another job is already running $RUN_ID ($PROV_DIR/.lock is held). Stopping."; exit 1
fi
if [[ -f "$PROV_DIR/DONE" && "${FORCE:-0}" != "1" ]]; then
  echo "$RUN_ID ($MODE) is already finished: $PROV_DIR/DONE. Nothing to do."; exit 0
fi

# ------------------------------------------------------------------ settings per mode
TRAIN_SIZE="$(train_size_for_task "$TASK")" || exit 1
RUN_GENERATION=1
if [[ -n "${TRAIN_SIZES:-}" ]]; then
  # Smaller provided train files. Zero-shot and the log-prob vs generation check come from
  # the largest-size run of the task, so they are not repeated here.
  TRAIN_SIZE="$TRAIN_SIZES"; RUN_GENERATION=0
fi
RUN_SEEDS="$SEEDS"; RUN_RATES="$LEARNING_RATES"; RUN_SAMPLES="$GENERATION_SAMPLES"
POST_METHODS="${POST_METHODS:-sft-continue dpo kto}"
if [[ "$MODE" == "smoke" ]]; then
  # Smallest data regime (50 examples), one seed, one learning rate: zero-shot, SFT
  # and SFT->DPO with the three negative strategies, then
  # the log-prob vs generation check. Set POST_METHODS="sft-continue dpo kto" to add the rest.
  TRAIN_SIZE=50; RUN_SEEDS="${SEEDS%% *}"; RUN_RATES="${LEARNING_RATES##* }"; RUN_SAMPLES=2
  POST_METHODS="${SMOKE_POST_METHODS:-dpo}"
fi
PROTOCOL_ARGS=(--skip-base-start --post-methods $POST_METHODS)
if [[ "${FROM_BASE:-0}" == "1" ]]; then
  # Cold-start check: only DPO and KTO from the base model, on cells the main run has finished.
  RUN_GENERATION=0; PROTOCOL_ARGS=(--from-base); RUN_RATES="$FROM_BASE_LEARNING_RATES"
  [[ "$MODE" == "smoke" ]] && RUN_RATES="${FROM_BASE_LEARNING_RATES##* }"
fi

# ------------------------------------------------------------------ environment
module purge >/dev/null 2>&1 || true
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || { echo "venv $VENV_DIR missing: run setup_env.sbatch first"; exit 1; }
export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1
export BEYOND_SFT_STAGE_LEDGER="$PROV_DIR/stage_ledger.jsonl" BEYOND_SFT_TASK="$TASK" BEYOND_SFT_DROP_CHECKPOINTS=1
NET_COMET=1; NET_DRIVE=1
# shellcheck disable=SC1091
[[ -f "$PROJECT_ROOT/compute_node_network.env" ]] && source "$PROJECT_ROOT/compute_node_network.env"
# shellcheck disable=SC1090
[[ -f "$SECRETS_FILE" ]] && source "$SECRETS_FILE"
TRACKING=false
if [[ -n "${COMET_API_KEY:-}" && "${COMET_API_KEY}" != "PASTE_YOUR_KEY" ]]; then
  TRACKING=true
  COMET_PROJECT_NAME="$(comet_project "$MODEL" "$TASK" "$MODE")"; export COMET_PROJECT_NAME
  if [[ "$NET_COMET" != "0" ]]; then
    # No internet on this node: log offline, upload later from the login node (sync_results.sh).
    export COMET_START_ONLINE=0 COMET_MODE=offline COMET_OFFLINE_DIRECTORY="$PROV_DIR/comet_offline"
    mkdir -p "$COMET_OFFLINE_DIRECTORY"
  fi
fi

# Runtime config: the Curnagl config + this run's storage paths.
RUNTIME_CONFIG="$PROV_DIR/runtime_config.yaml"
cat > "$RUNTIME_CONFIG" <<EOF
extends: $SUBMIT_DIR/$MODEL_CONFIG
project:
  outputs_root: $MODE_ROOT/outputs/$MODEL
  results_root: $MODE_ROOT/results/$MODEL
tracking:
  enabled: $TRACKING
  project_name: ${COMET_PROJECT_NAME:-beyond-sft-curnagl}
EOF

# ------------------------------------------------------------------ records + power
python -m pip freeze > "$ATTEMPT_DIR/pip_freeze.txt" 2>/dev/null
nvidia-smi -q > "$ATTEMPT_DIR/nvidia_smi_q.txt" 2>/dev/null
{ module list 2>&1; echo; df -h "$PROJECT_ROOT"; } > "$ATTEMPT_DIR/modules_and_disk.txt" 2>&1
python scripts/run_manifest.py start --attempt-dir "$ATTEMPT_DIR" --task "$TASK" --mode "$MODE" \
  --hash-file "$RUNTIME_CONFIG" --hash-file "$MODEL_CONFIG" --hash-file "configs/${MODEL}_revision.yaml" \
  --hash-file "configs/${MODEL}.yaml"
bash hpc/curnagl/power_sampler.sh "$ATTEMPT_DIR/power.csv" 5 &
SAMPLER=$!
disown "$SAMPLER"   # no "Terminated" noise when it is stopped

# ------------------------------------------------------------------ signal handling
CHILD=""; TIME_UP=0
on_time_limit() {
  echo "=== $(date -Is) USR1: time limit in 15 min, stopping the current stage to requeue ==="
  TIME_UP=1
  [[ -n "$CHILD" ]] && kill -TERM -- "-$CHILD" 2>/dev/null
}
trap on_time_limit USR1

run_step() {  # name command...  (own process group, so a stop reaches every child process)
  local name="$1"; shift
  [[ "$TIME_UP" == "1" ]] && return 99
  echo "=== $(date -Is) step $name: $* ==="
  setsid python scripts/run_manifest.py step --name "$name" -- "$@" &
  CHILD=$!
  local rc=0
  wait "$CHILD"; rc=$?
  while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; rc=$?; done   # wait again after a trapped signal
  CHILD=""
  [[ "$TIME_UP" == "1" ]] && return 99
  return "$rc"
}

finish() {  # status exit_code
  local status="$1" code="$2"
  kill "$SAMPLER" 2>/dev/null
  local comet_flag=""; [[ "$TRACKING" == "true" ]] && comet_flag="--comet"
  python scripts/run_manifest.py end --attempt-dir "$ATTEMPT_DIR" --task-dir "$PROV_DIR" --task "$TASK" \
    --mode "$MODE" --status "$status" --exit-code "$code" $comet_flag
  sacct -j "$SLURM_JOB_ID" -P --format=JobID,JobName%40,Partition,Account,AllocTRES%80,Submit,Start,End,Elapsed,State,ExitCode,MaxRSS,ConsumedEnergyRaw \
    > "$ATTEMPT_DIR/sacct.txt" 2>&1
  python scripts/run_manifest.py footprint --task-dir "$PROV_DIR" > /dev/null 2>&1
  [[ -f "$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" ]] && cp "$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out" "$ATTEMPT_DIR/job.log"
  # Small copy outside /scratch (results, predictions, provenance; no adapters).
  mkdir -p "$RESULTS_BACKUP/runs_$MODE"
  rsync -a --exclude 'adapter/' --exclude 'trainer/' --exclude 'checkpoint-*/' \
    --exclude 'comet_offline/' --exclude '.lock' \
    "$MODE_ROOT/results" "$MODE_ROOT/provenance" "$RESULTS_BACKUP/runs_$MODE/" 2>/dev/null
  rsync -a --exclude 'adapter/' --exclude 'trainer/' \
    --include '*/' --include '*.csv' --include '*.json' --include '*.jsonl' --exclude '*' \
    "$MODE_ROOT/outputs/$MODEL/$TASK" "$RESULTS_BACKUP/runs_$MODE/outputs$([[ $MODEL != llama31 ]] && echo "_$MODEL")/" 2>/dev/null
  if [[ "$NET_DRIVE" == "0" ]]; then
    bash hpc/curnagl/sync_results.sh "$MODE" "$TASK" "$RUN_ID" || echo "Drive sync failed; run  MODEL=$MODEL bash hpc/curnagl/sync_results.sh $MODE $TASK $RUN_ID  on the login node."
  else
    echo "Compute node has no Drive access: run  MODEL=$MODEL bash hpc/curnagl/sync_results.sh $MODE $TASK $RUN_ID  on the login node."
  fi
}

# ------------------------------------------------------------------ the task
RC=0
run_step protocol python scripts/train.py protocol --config "$RUNTIME_CONFIG" --task "$TASK" \
  --seeds $RUN_SEEDS --train-sizes $TRAIN_SIZE --learning-rates $RUN_RATES \
  "${PROTOCOL_ARGS[@]}" || RC=$?
if [[ $RC -eq 0 && "$RUN_GENERATION" == "1" ]]; then
  SAMPLE_ARGS=(); [[ "$RUN_SAMPLES" -gt 0 ]] && SAMPLE_ARGS=(--sample "$RUN_SAMPLES")
  run_step logprob-vs-generation python scripts/compare_scoring.py --config "$RUNTIME_CONFIG" --task "$TASK" \
    --train-size "$TRAIN_SIZE" --seeds $RUN_SEEDS "${SAMPLE_ARGS[@]}" || RC=$?
fi
if [[ $RC -eq 0 ]]; then
  # A from-base run writes only tables/from_base/ and never rewrites the main tables.
  STATS_ARGS=(); [[ "${FROM_BASE:-0}" == "1" ]] && STATS_ARGS=(--from-base-only)
  run_step stats python scripts/stats.py --config "$RUNTIME_CONFIG" --task "$TASK" "${STATS_ARGS[@]}" || RC=$?
fi

if [[ $RC -eq 0 ]]; then
  date -Is > "$PROV_DIR/DONE"
  finish completed 0
  echo "=== $(date -Is) $RUN_ID finished. Results: $MODE_ROOT/results/$MODEL/$TASK ==="
  exit 0
elif [[ $RC -eq 99 ]]; then
  if (( RESTART < MAX_REQUEUES )); then
    finish time_limit_requeued 99
    echo "=== requeueing (restart $((RESTART + 1)) of at most $MAX_REQUEUES) ==="
    flock -u 9
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
  finish time_limit_gave_up 99
  echo "=== time limit reached $MAX_REQUEUES times; resubmit with a longer --time (finished stages are kept) ==="
  exit 1
else
  finish failed "$RC"
  echo "=== $TASK stopped with an error (exit $RC). Finished stages are kept; fix and resubmit. ==="
  exit "$RC"
fi
