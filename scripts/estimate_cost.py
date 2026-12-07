"""Estimate GPU time, cost and energy of one task on the Curnagl GH200, before running it.

    python scripts/estimate_cost.py --task ds4_task2
    python scripts/estimate_cost.py --all-tasks
    python scripts/estimate_cost.py --task ds1_task6 --calibrate /scratch/$USER/beyond_sft/runs_full/provenance/ds4_task2

The stage list is the one `train.py protocol` + `compare_scoring.py` run (baseline, then per
seed: SFT, and per learning rate continued SFT, one SFT->DPO per strategy, SFT->KTO; then
greedy and sampled generation). Optimizer steps come from the config exactly as training
computes them; tokens per example from the task's prompt template and texts.

Throughput is a prior for a 4-bit Llama 3.1 8B with LoRA and gradient checkpointing on one
GH200, not a measurement; other models are scaled by MODEL_RELATIVE_COST (a guess from
parameter count until one of their runs has finished). After the first task (or the --smoke run) has finished,
`--calibrate <provenance dir>` rescales every stage kind by measured / predicted time from
that task's stage ledger, which makes the next tasks' estimates much tighter. To estimate a
model from another model's finished run, pass that run's config with `--calibration-config`:
the measured times are then scaled by the ratio of the two models' relative costs.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import _bootstrap  # noqa: F401

from topic_alignment.config import FROM_BASE_STRATEGIES, load_config, stage_budget
from topic_alignment.provenance import read_jsonl
from topic_alignment.utils import resolve_path

# ------------------------------------------------------------------ throughput prior (GH200)
SECONDS_PER_KTOKEN_TRAIN = 0.25  # forward + backward, QLoRA 8B + gradient checkpointing (~4k tokens/s)
STEP_OVERHEAD_S = 0.15  # optimizer step, logging, dataloader
SECONDS_PER_KTOKEN_SCORE = 0.12  # forward only, one candidate sequence
SCORE_OVERHEAD_S = 0.04  # per item
DECODE_SECONDS_PER_TOKEN = 0.025  # 4-bit decoding, batch 1
# Curnagl gpu-gh rates from the cluster's `Scost` tool (same as run_manifest.py).
DEFAULT_GPU_RATE = 0.281  # CHF per GPU-hour
DEFAULT_CPU_RATE = 0.00426  # CHF per CPU-hour
DEFAULT_MEMORY_RATE = 0.000198  # CHF per GB-hour above 4 GB per CPU
PROCESS_START_S = 25  # Python + Unsloth import
MODEL_LOAD_S = 50  # 4-bit 8B from the local cache, LoRA attach
CPU_STAGE_S = 20  # tag-hard-cases / build-preferences (no model)
DPO_COST_FACTOR = 2.67  # chosen + rejected, policy f+b and reference forward
KTO_COST_FACTOR = 2.0  # policy f+b, reference forward, KL batch
MODULE_POWER_KW = 0.60  # average GH200 module power while training (assumption)
CHARS_PER_TOKEN = 4.0
ANSWER_TOKENS = 12

# GPU time relative to Llama 3.1 8B, matched on base_model_id. Gemma 3 12B: 1.5x the
# parameters, plus the larger vocabulary in the output layer.
MODEL_RELATIVE_COST = {"meta-llama-3.1-8b": 1.0, "gemma-3-12b": 1.7}

TASK_SIZES = {"ds4_task2": 1000, "ds1_task6": 500, "ds3_task6": 500}


@dataclass
class Stage:
    kind: str
    label: str
    seconds: float


def _read_rows(path: Path, text_column: str) -> tuple[int, float]:
    import pandas as pd

    frame = pd.read_csv(path)
    texts = frame[text_column].astype(str)
    return len(frame), float(texts.str.len().mean())


def _prompt_info(task_cfg: dict) -> tuple[int, int]:
    """(prompt template length in chars, number of labels) from the task's mapping file."""
    path = resolve_path(task_cfg["mapping_path"])
    with open(path, encoding=task_cfg.get("mapping_encoding", "utf-8"), newline="") as handle:
        for row in csv.DictReader(handle, delimiter=task_cfg.get("mapping_delimiter", ",")):
            if str(row.get("dataset_number")) == str(task_cfg["mapping_dataset_number"]) and str(
                row.get("task_number")
            ) == str(task_cfg["mapping_task_number"]):
                labels = [label.strip() for label in str(row.get("labelset", "")).split(",") if label.strip()]
                return len(row.get("zero_shot_prompt") or ""), max(2, len(labels))
    return 2000, 4


def _train_seconds(steps: int, batch: int, tokens: float, factor: float = 1.0) -> float:
    return steps * (batch * tokens / 1000 * SECONDS_PER_KTOKEN_TRAIN * factor + STEP_OVERHEAD_S)


def _score_seconds(items: int, tokens: float, labels: int) -> float:
    return items * (SCORE_OVERHEAD_S + labels * (tokens + ANSWER_TOKENS) / 1000 * SECONDS_PER_KTOKEN_SCORE)


def _generate_seconds(items: int, tokens: float, samples: int) -> float:
    prefill = tokens / 1000 * SECONDS_PER_KTOKEN_SCORE
    # Samples are drawn in one batched call; decoding cost grows slowly with the batch.
    return items * (prefill + ANSWER_TOKENS * DECODE_SECONDS_PER_TOKEN * (1 + 0.15 * (samples - 1)))


def model_relative_cost(config: dict) -> float:
    model_id = str(config["model"]["base_model_id"]).lower()
    for key, value in MODEL_RELATIVE_COST.items():
        if key in model_id:
            return value
    raise SystemExit(f"no MODEL_RELATIVE_COST entry for {model_id}: add one to scripts/estimate_cost.py")


def run_task(run_dir_name: str) -> str:
    """Task key of a provenance folder: ds4_task2, gemma3__ds4_task2, ds1_task6__sizes_50-100."""
    for part in run_dir_name.split("__"):
        if part in TASK_SIZES:
            return part
    raise SystemExit(f"cannot tell the task of {run_dir_name}: pass --calibrate-task")


def plan(config_path: str, task: str, train_size: int, seeds: int, learning_rates: int, samples: int,
         from_base: bool = False) -> tuple[list[Stage], dict]:
    config = load_config(config_path, task_key=task)
    task_cfg = config["task"]
    samples_dir = resolve_path(task_cfg["samples_dir"])
    train_rows, train_chars = _read_rows(
        samples_dir / task_cfg["external_train_pattern"].format(train_size=train_size), task_cfg["text_column"]
    )
    test_rows, test_chars = _read_rows(samples_dir / task_cfg["external_test_filename"], task_cfg["text_column"])
    prompt_chars, labels = _prompt_info(task_cfg)
    train_tokens = (prompt_chars + train_chars) / CHARS_PER_TOKEN + ANSWER_TOKENS
    test_tokens = (prompt_chars + test_chars) / CHARS_PER_TOKEN

    sft = config["sft"]
    sft_batch = int(sft["per_device_train_batch_size"]) * int(sft["gradient_accumulation_steps"])
    sft_steps = math.ceil(train_rows * float(sft["num_train_epochs"]) / sft_batch)
    post = stage_budget(config, "sft", train_rows) or {
        "max_steps": math.ceil(train_rows * 2 / 16),
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
    }
    post_batch = int(post["per_device_train_batch_size"]) * int(post["gradient_accumulation_steps"])
    post_steps = int(post["max_steps"])
    dpo_strategies = list(config["dpo"]["strategies"])
    process = PROCESS_START_S + MODEL_LOAD_S

    if from_base:
        # No SFT, zero-shot or generation: DPO and KTO from the base model, with the SFT stage's steps.
        stages = []
        test_scoring = MODEL_LOAD_S + _score_seconds(test_rows, test_tokens, labels)
        for seed_index in range(seeds):
            for lr_index in range(learning_rates):
                for kind, name, factor in [
                    *(("dpo", f"DPO {strategy}", DPO_COST_FACTOR) for strategy in FROM_BASE_STRATEGIES),
                    ("kto", "KTO", KTO_COST_FACTOR),
                ]:
                    stages.append(Stage(
                        kind, f"seed#{seed_index + 1} lr#{lr_index + 1} {name} from base",
                        (process + MODEL_LOAD_S + _train_seconds(sft_steps, sft_batch, train_tokens, factor) + test_scoring)
                        * model_relative_cost(config),
                    ))
        stages.append(Stage("cpu", "stats + tables", 60))
        return stages, {"train_rows": train_rows, "test_rows": test_rows, "labels": labels, "steps": sft_steps,
                        "dpo_strategies": len(FROM_BASE_STRATEGIES), "model_relative_cost": model_relative_cost(config)}

    stages: list[Stage] = [Stage("score", "baseline zero-shot scoring", process + _score_seconds(test_rows, test_tokens, labels))]
    for seed_index in range(seeds):
        seed = f"seed#{seed_index + 1}"
        stages.append(
            Stage(
                "sft",
                f"{seed} SFT ({sft_steps} steps x {sft_batch})",
                process
                + _train_seconds(sft_steps, sft_batch, train_tokens)
                + MODEL_LOAD_S
                + _score_seconds(2 * train_rows + test_rows, test_tokens, labels),
            )
        )
        stages.append(Stage("cpu", f"{seed} tag-hard-cases", CPU_STAGE_S))
        stages.append(Stage("cpu", f"{seed} build-preferences", CPU_STAGE_S))
        test_scoring = MODEL_LOAD_S + _score_seconds(test_rows, test_tokens, labels)
        for lr_index in range(learning_rates):
            lr = f"lr#{lr_index + 1}"
            stages.append(
                Stage("sft-continue", f"{seed} {lr} continued SFT ({post_steps} steps x {post_batch})",
                      process + _train_seconds(post_steps, post_batch, train_tokens) + test_scoring)
            )
            for strategy in dpo_strategies:
                stages.append(
                    Stage("dpo", f"{seed} {lr} SFT->DPO {strategy}",
                          process + MODEL_LOAD_S + _train_seconds(post_steps, post_batch, train_tokens, DPO_COST_FACTOR) + test_scoring)
                )
            stages.append(
                Stage("kto", f"{seed} {lr} SFT->KTO",
                      process + MODEL_LOAD_S + _train_seconds(post_steps, post_batch, train_tokens, KTO_COST_FACTOR) + test_scoring)
            )
    for run in ["zero-shot"] + [f"SFT seed#{index + 1}" for index in range(seeds)]:
        stages.append(Stage("generation", f"generation T=0 {run}", process + _generate_seconds(test_rows, test_tokens, 1)))
        if samples:
            stages.append(Stage("generation", f"generation T=1 x{samples} {run}", process + _generate_seconds(test_rows, test_tokens, samples)))
    stages.append(Stage("cpu", "stats + tables", 60))
    info = {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "labels": labels,
        "tokens_per_train_example": round(train_tokens),
        "tokens_per_test_example": round(test_tokens),
        "sft_steps": sft_steps,
        "post_steps": post_steps,
        "dpo_strategies": len(dpo_strategies),
    }
    scale = model_relative_cost(config)
    if scale != 1.0:
        info["model_relative_cost"] = scale
        for stage in stages:
            if stage.kind != "cpu":
                stage.seconds *= scale
    return stages, info


STAGE_KIND = [
    (re.compile(r"^sft-continue\b"), "sft-continue"),
    (re.compile(r"^sft\b"), "sft"),
    # Only in ledgers from before hard_negative_oof was dropped; kept so they can still calibrate.
    (re.compile(r"^oof-score\b"), "oof-score"),
    (re.compile(r"^dpo\b"), "dpo"),
    (re.compile(r"^kto\b"), "kto"),
    (re.compile(r"^score\b"), "score"),
    (re.compile(r"^generation\b"), "generation"),
    (re.compile(r"^(tag-hard-cases|build-preferences|stats)\b"), "cpu"),
]


def calibration_factors(provenance_dir: Path, predicted: dict[str, float], counts: dict[str, int]) -> dict[str, float]:
    """measured / predicted mean seconds per stage kind, from a finished task's ledger.

    `predicted` and `counts` describe the run that produced the ledger (same task and size).
    """
    measured: dict[str, list[float]] = defaultdict(list)
    for row in read_jsonl(provenance_dir / "stage_ledger.jsonl"):
        if row.get("event") != "end" or row.get("level") != "stage" or row.get("status") != "completed":
            continue
        for pattern, kind in STAGE_KIND:
            if pattern.search(str(row.get("stage", ""))):
                measured[kind].append(float(row.get("duration_s") or 0))
                break
    factors = {}
    for kind, values in measured.items():
        if kind in predicted and counts.get(kind):
            factors[kind] = (sum(values) / len(values)) / (predicted[kind] / counts[kind])
    return factors


def _per_kind(stages: list[Stage]) -> tuple[dict[str, float], dict[str, int]]:
    seconds: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for stage in stages:
        seconds[stage.kind] += stage.seconds
        counts[stage.kind] += 1
    return seconds, counts


def walltime(hours: float, margin: float) -> str:
    total_minutes = int(math.ceil(hours * margin * 60 / 30) * 30)
    total_minutes = max(60, min(total_minutes, 48 * 60))
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}:00"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/llama31_curnagl.yaml")
    parser.add_argument("--task", default=None)
    parser.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--train-size", type=int, nargs="+", default=None, help="Default: the task's largest size.")
    parser.add_argument("--added-sizes", action="store_true",
                        help="Sizes added to a task whose largest-size run exists: no zero-shot scoring, no generation check.")
    parser.add_argument("--from-base", action="store_true", help="Only DPO/KTO from the base model (no SFT).")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--learning-rates", type=int, default=3)
    parser.add_argument("--samples", type=int, default=5, help="T=1 samples in the generation check (0 = greedy only).")
    parser.add_argument("--calibrate", default=None, help="Provenance dir of a finished task (has stage_ledger.jsonl).")
    parser.add_argument("--calibrate-task", default=None, help="Task of the --calibrate run (default: from the dir name).")
    parser.add_argument("--calibration-config", default=None,
                        help="Config of the --calibrate run when it used another model (default: --config).")
    parser.add_argument("--calibrate-train-size", type=int, default=None)
    parser.add_argument("--calibrate-seeds", type=int, default=None)
    parser.add_argument("--calibrate-learning-rates", type=int, default=None)
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--mem-gb", type=float, default=64)
    parser.add_argument("--gpu-rate", type=float, default=DEFAULT_GPU_RATE, help="CHF per GPU-hour (Curnagl Scost rate).")
    parser.add_argument("--cpu-rate", type=float, default=DEFAULT_CPU_RATE, help="CHF per CPU-hour.")
    parser.add_argument("--memory-rate", type=float, default=DEFAULT_MEMORY_RATE, help="CHF per GB-hour above 4 GB per CPU.")
    parser.add_argument("--margin", type=float, default=1.5, help="Walltime = estimate x margin.")
    parser.add_argument("--print-walltime", action="store_true", help="Print only the recommended --time.")
    parser.add_argument("--quiet", action="store_true", help="Totals only, no per-stage table.")
    args = parser.parse_args()

    tasks = list(TASK_SIZES) if args.all_tasks else [args.task]
    if tasks == [None]:
        parser.error("give --task or --all-tasks")

    factors: dict[str, float] = {}
    if args.calibrate:
        calibrate_dir = Path(args.calibrate)
        calibrate_task = args.calibrate_task or run_task(calibrate_dir.name)
        calibrate_size = args.calibrate_train_size or TASK_SIZES[calibrate_task]
        reference, _ = plan(
            args.calibration_config or args.config, calibrate_task, calibrate_size,
            args.calibrate_seeds or args.seeds, args.calibrate_learning_rates or (3 if args.from_base else args.learning_rates),
            args.samples,
        )
        factors = calibration_factors(calibrate_dir, *_per_kind(reference))

    rate_per_hour = args.gpu_rate + args.cpus * args.cpu_rate + max(0.0, args.mem_gb - 4 * args.cpus) * args.memory_rate
    grand_hours = 0.0
    for task in tasks:
        sizes = args.train_size or [TASK_SIZES[task]]
        size = " + ".join(str(value) for value in sizes)
        stages, info = [], {}
        for value in sizes:
            size_stages, info = plan(args.config, task, value, args.seeds, args.learning_rates, args.samples, args.from_base)
            if args.added_sizes:
                size_stages = [stage for stage in size_stages if stage.kind not in ("score", "generation")]
            stages += size_stages
        for stage in stages:
            stage.seconds *= factors.get(stage.kind, 1.0)
        hours = sum(stage.seconds for stage in stages) / 3600
        grand_hours += hours
        if args.print_walltime:
            print(walltime(hours, args.margin))
            continue
        energy = hours * MODULE_POWER_KW
        print(f"\n=== {task}  (train size {size}, {args.seeds} seeds, {args.learning_rates} learning rates) ===")
        print("data:", ", ".join(f"{key}={value}" for key, value in info.items()))
        if factors:
            print("calibrated from", args.calibrate, {kind: round(value, 2) for kind, value in factors.items()})
        else:
            print("NOT calibrated: prior throughput; real time is typically within 0.6x-1.6x of this.")
        if not args.quiet:
            by_kind, counts = _per_kind(stages)
            print(f"{'stage kind':<14}{'runs':>6}{'hours':>9}")
            for kind in sorted(by_kind, key=by_kind.get, reverse=True):
                print(f"{kind:<14}{counts[kind]:>6}{by_kind[kind] / 3600:>9.2f}")
        low, high = (hours, hours) if factors else (hours * 0.6, hours * 1.6)
        print(f"GPU time      : {hours:.1f} h (range {low:.1f}-{high:.1f} h) on 1 GH200")
        print(f"Cost          : {hours * rate_per_hour:.2f} CHF (range {low * rate_per_hour:.2f}-{high * rate_per_hour:.2f}) "
              f"at {rate_per_hour:.3f} CHF/h = 1 GPU x {args.gpu_rate} + {args.cpus} CPU x {args.cpu_rate} "
              f"+ {max(0.0, args.mem_gb - 4 * args.cpus):g} GB extra memory x {args.memory_rate}")
        print(f"Energy        : {energy:.1f} kWh IT ({MODULE_POWER_KW} kW module assumed; no PUE or carbon intensity applied)")
        print(f"Walltime to request: --time={walltime(hours, args.margin)} (estimate x {args.margin}; a job that runs out is requeued and resumes)")
    if len(tasks) > 1 and not args.print_walltime:
        print(f"\nAll tasks: {grand_hours:.1f} h, {grand_hours * rate_per_hour:.2f} CHF (Curnagl Scost rates; run Scost on hpc/curnagl/run_task.sbatch to recheck).")


if __name__ == "__main__":
    main()
