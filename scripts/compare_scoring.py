"""Compare log-prob scoring with free generation on the zero-shot model and the SFT stage.

For the zero-shot run and every finished SFT seed, runs `score_generation.py` for each
requested generation setting (skipped when its output already exists), then writes

    <results_root>/tables/logprob_vs_generation_by_run.csv   one row per run and setting
    <results_root>/tables/logprob_vs_generation.csv          pooled over seeds, with CIs

Example:

    python scripts/compare_scoring.py --task ds4_task2 --train-size 1000 --sample 5
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from topic_alignment.config import load_config
from topic_alignment.data import prepare_dataset_artifacts
from topic_alignment.generation import generation_tag
from topic_alignment.provenance import ledger_stage
from topic_alignment.scoring_comparison import stage_run_dirs, write_scoring_comparison

SCRIPTS_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/llama31_revision.yaml")
    parser.add_argument("--task", default=None, help="Task key from the config task_registry.")
    parser.add_argument("--train-size", default=None, help="Only SFT runs of this train size.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Only these SFT seeds.")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Also generate this many sampled outputs per item (temperature --temperature). 0 = greedy only.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--tables-only", action="store_true", help="Skip generation; rebuild the tables.")
    args = parser.parse_args()

    config = load_config(args.config, task_key=args.task)
    settings = [("greedy", 1)]
    if args.sample > 0:
        settings.append(("sample", args.sample))
    tags = [generation_tag(mode, args.temperature, samples) for mode, samples in settings]

    if not args.tables_only:
        # The processed test split lives on the runtime disk; rebuild it on a fresh runtime.
        prepare_dataset_artifacts(config)
        for record in stage_run_dirs(config, args.train_size):
            if record["stage"] == "sft" and args.seeds and record["seed"] not in args.seeds:
                continue
            for (mode, samples), tag in zip(settings, tags):
                if (record["run_dir"] / f"generation_{tag}.csv").exists():
                    print(f"[compare] {record['run']} {tag}: already generated, skipping.")
                    continue
                command = [
                    sys.executable,
                    str(SCRIPTS_DIR / "score_generation.py"),
                    "--config", args.config,
                    "--run", record["run"],
                    "--mode", mode,
                    "--num-samples", str(samples),
                    "--temperature", str(args.temperature),
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--seed", str(record["seed"] or 11),
                ]
                if args.task:
                    command += ["--task", args.task]
                print("[compare]", " ".join(command), flush=True)
                # A fresh process per run frees GPU memory between models.
                with ledger_stage(f"generation run={record['run']} {tag}", "score_generation.py", command[2:]):
                    subprocess.run(command, check=True)

    print(json.dumps(write_scoring_comparison(config, tags, args.train_size, n_boot=args.n_boot), indent=2))


if __name__ == "__main__":
    main()
